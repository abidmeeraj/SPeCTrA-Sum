#!/usr/bin/env python3
"""
Decoder Adapter (g_text) for projecting decoder hidden states to SigLIP embedding space.

This adapter enables the decoder to learn image-text alignment through the L_global loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderAdapter(nn.Module):
    """
    Projects decoder hidden states to SigLIP embedding space.
    
    Architecture:
        decoder_hidden [d] → Linear [d → 1152] → LayerNorm → L2-normalize
    
    The projection g_text is trainable and receives gradients from L_global loss.
    """
    
    def __init__(
        self,
        decoder_hidden_dim: int,
        siglip_dim: int = 1152,
        dropout: float = 0.1
    ):
        """
        Initialize decoder adapter.
        
        Args:
            decoder_hidden_dim: Decoder hidden state dimension (e.g., 3584 for Qwen2-7B)
            siglip_dim: SigLIP embedding dimension (1152 for SO400M)
            dropout: Dropout probability for regularization
        """
        super().__init__()
        
        self.decoder_hidden_dim = decoder_hidden_dim
        self.siglip_dim = siglip_dim
        
        # Simple linear projection (as specified in design)
        self.projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden_dim, siglip_dim),
            nn.LayerNorm(siglip_dim)
        )
        
        # Initialize with appropriate values for effective learning
        self._init_weights()
    
    def _init_weights(self):
        """
        Initialize weights for effective gradient flow.
        
        Previous issue: gain=0.02 caused very small outputs and ineffective learning.
        Fix: Use standard gain for meaningful gradient flow.
        """
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                # Use higher gain for effective learning
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, decoder_hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Project decoder hidden states to SigLIP embedding space.
        
        Args:
            decoder_hidden_states: [batch_size, seq_len, decoder_hidden_dim]
                                   or [batch_size, decoder_hidden_dim] if already pooled
        
        Returns:
            student_text_emb: [batch_size, siglip_dim] L2-normalized embeddings
        """
        # Mean pool over sequence dimension if needed
        if decoder_hidden_states.dim() == 3:
            # [batch_size, seq_len, hidden_dim] → [batch_size, hidden_dim]
            pooled = decoder_hidden_states.mean(dim=1)
        else:
            pooled = decoder_hidden_states
        
        # Project to SigLIP dimension
        projected = self.projection(pooled)  # [batch_size, siglip_dim]
        
        # L2 normalize
        normalized = F.normalize(projected, p=2, dim=-1)
        
        return normalized


class DualNegativeMemoryBank(nn.Module):
    """
    Maintains separate FIFO queues for text and image embeddings (MoCo-style).
    
    Stores paired (image, text) embeddings from previous samples to serve as
    negatives for contrastive learning with small batch sizes.
    
    NOTE: This is now an nn.Module so buffers are properly registered and
    moved with .to() calls.
    """
    
    def __init__(
        self,
        queue_size: int = 4096,
        embedding_dim: int = 1152,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16
    ):
        """
        Initialize dual memory bank.
        
        Args:
            queue_size: Number of negative pairs to maintain
            embedding_dim: Dimension of embeddings (1152 for SigLIP)
            device: Device to store queues on
            dtype: Data type for queues (should match model dtype)
        """
        super().__init__()
        
        self.queue_size = queue_size
        self.embedding_dim = embedding_dim
        
        # Register queues as buffers so they're moved with .to() calls
        # Initialize with random normalized embeddings
        image_queue = torch.randn(queue_size, embedding_dim, dtype=dtype, device=device)
        image_queue = F.normalize(image_queue, p=2, dim=1)
        self.register_buffer('image_queue', image_queue)
        
        text_queue = torch.randn(queue_size, embedding_dim, dtype=dtype, device=device)
        text_queue = F.normalize(text_queue, p=2, dim=1)
        self.register_buffer('text_queue', text_queue)
        
        # Register pointer as buffer (long type)
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long))
        
        self.is_full = False  # Track if queue has been filled once (not a tensor)
    
    @torch.no_grad()
    def enqueue_dequeue(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor
    ):
        """
        Add new paired embeddings and remove oldest.
        
        Args:
            image_emb: [batch_size, embedding_dim] image embeddings (detached)
            text_emb: [batch_size, embedding_dim] text embeddings (detached)
        """
        batch_size = image_emb.shape[0]
        assert batch_size <= self.queue_size, "Batch size cannot exceed queue size"
        
        # Ensure embeddings are on correct device/dtype and detached
        image_emb = image_emb.detach().to(self.image_queue.device).to(self.image_queue.dtype)
        text_emb = text_emb.detach().to(self.text_queue.device).to(self.text_queue.dtype)
        
        # Get current pointer position (buffer is tensor)
        ptr = int(self.ptr.item())
        
        # Replace oldest embeddings (FIFO)
        if ptr + batch_size <= self.queue_size:
            # Fits without wrapping
            self.image_queue[ptr:ptr + batch_size] = image_emb
            self.text_queue[ptr:ptr + batch_size] = text_emb
            self.ptr[0] = (ptr + batch_size) % self.queue_size
        else:
            # Wrap around
            remaining = self.queue_size - ptr
            self.image_queue[ptr:] = image_emb[:remaining]
            self.text_queue[ptr:] = text_emb[:remaining]
            self.image_queue[:batch_size - remaining] = image_emb[remaining:]
            self.text_queue[:batch_size - remaining] = text_emb[remaining:]
            self.ptr[0] = batch_size - remaining
        
        # Mark as full after first complete cycle
        if self.ptr.item() == 0:
            self.is_full = True
    
    def get_negative_images(self) -> torch.Tensor:
        """
        Get all image embeddings as negatives.
        
        Returns:
            [queue_size, embedding_dim] image embeddings
        """
        return self.image_queue.clone()
    
    def get_negative_texts(self) -> torch.Tensor:
        """
        Get all text embeddings as negatives.
        
        Returns:
            [queue_size, embedding_dim] text embeddings
        """
        return self.text_queue.clone()
    
    def size(self) -> int:
        """Return effective size (number of valid negatives in queue)."""
        return self.queue_size if self.is_full else int(self.ptr.item())
    
    def reset(self):
        """Reset the queue (useful for validation/testing)."""
        device = self.image_queue.device
        dtype = self.image_queue.dtype
        
        image_queue = torch.randn(
            self.queue_size, self.embedding_dim, device=device, dtype=dtype
        )
        self.image_queue.copy_(F.normalize(image_queue, p=2, dim=1))
        
        text_queue = torch.randn(
            self.queue_size, self.embedding_dim, device=device, dtype=dtype
        )
        self.text_queue.copy_(F.normalize(text_queue, p=2, dim=1))
        
        self.ptr[0] = 0
        self.is_full = False

