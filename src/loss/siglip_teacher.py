#!/usr/bin/env python3
"""
Frozen SigLIP teacher for computing text and image embeddings.
Used for VarDPP loss computation with stop-grad to prevent backprop.
"""

import torch
import torch.nn as nn
from typing import List, Union
from PIL import Image
from transformers import AutoProcessor, AutoModel


class SigLIPTeacher(nn.Module):
    """
    Frozen SigLIP model for extracting normalized text and image embeddings.
    All outputs are L2-normalized and detached (no gradients).
    """
    
    def __init__(
        self,
        model_id: str = "google/siglip-so400m-patch14-384",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16
    ):
        """
        Initialize frozen SigLIP teacher.
        
        Args:
            model_id: HuggingFace model ID for SigLIP
            device: Device to load model on
            dtype: Data type for model (float16 for memory efficiency)
        """
        super().__init__()
        
        print(f"[SigLIPTeacher] Loading frozen SigLIP model: {model_id}")
        
        # Load model and processor
        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device,
            attn_implementation='sdpa',  # Scaled Dot Product Attention (PyTorch 2.x)
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.model.eval()  # Set to eval mode
        self.device = device
        self.dtype = dtype
        
        # Get embedding dimension from SigLIP config structure
        # According to https://huggingface.co/docs/transformers/en/model_doc/siglip
        # SigLIP has text_config and vision_config, both should have hidden_size
        # The embeddings from both encoders are projected to the same space
        
        self.embedding_dim = None
        
        # Method 1: Try vision_config.hidden_size (recommended for SigLIP)
        # This is the output dimension from the vision encoder
        if hasattr(self.model.config, 'vision_config') and hasattr(self.model.config.vision_config, 'hidden_size'):
            self.embedding_dim = self.model.config.vision_config.hidden_size
            print(f"[SigLIPTeacher] Found embedding_dim via config.vision_config.hidden_size")
        
        # Method 2: Try text_config.hidden_size as fallback
        elif hasattr(self.model.config, 'text_config') and hasattr(self.model.config.text_config, 'hidden_size'):
            self.embedding_dim = self.model.config.text_config.hidden_size
            print(f"[SigLIPTeacher] Found embedding_dim via config.text_config.hidden_size")
        
        # Method 3: Infer from actual model output (most reliable)
        if self.embedding_dim is None:
            try:
                print(f"[SigLIPTeacher] Config attributes not found, inferring from model output...")
                # Create dummy input and check output shape
                dummy_text = ["test"]
                dummy_inputs = self.processor(text=dummy_text, return_tensors='pt').to(device)
                with torch.no_grad():
                    dummy_output = self.model.get_text_features(**dummy_inputs)
                self.embedding_dim = dummy_output.shape[-1]
                print(f"[SigLIPTeacher] Inferred embedding_dim from model output: {self.embedding_dim}")
            except Exception as e:
                print(f"[SigLIPTeacher] ⚠️ Could not infer embedding dim: {e}")
                # Fallback to known value for SO400M
                # According to the model card, SO400M uses 1152-dim embeddings
                self.embedding_dim = 1152
                print(f"[SigLIPTeacher] Using fallback embedding_dim: {self.embedding_dim}")
        
        print(f"[SigLIPTeacher] ✅ Loaded with embedding_dim={self.embedding_dim}")
    
    @staticmethod
    def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """L2 normalize embeddings along last dimension."""
        return x / (x.norm(dim=-1, keepdim=True) + eps)
    
    @torch.no_grad()
    def embed_text(
        self, 
        texts: Union[str, List[str]], 
        max_length: int = 64
    ) -> torch.Tensor:
        """
        Embed text(s) into normalized feature vectors.
        
        Args:
            texts: Single text string or list of texts
            max_length: Maximum sequence length for tokenization
            
        Returns:
            Tensor of shape [num_texts, embedding_dim] with L2-normalized embeddings
            (dtype matches self.dtype)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize
        inputs = self.processor(
            text=texts,
            padding='max_length',
            max_length=max_length,
            truncation=True,
            return_tensors='pt'
        ).to(self.device)
        
        # Extract features
        feats = self.model.get_text_features(**inputs)  # [N, embedding_dim]
        
        # Normalize and detach (convert to specified dtype)
        normalized = self._l2_normalize(feats.to(self.dtype))
        
        return normalized.detach()
    
    @torch.no_grad()
    def embed_images(
        self, 
        images: Union[Image.Image, List[Image.Image], torch.Tensor]
    ) -> torch.Tensor:
        """
        Embed image(s) into normalized feature vectors.
        
        Args:
            images: Single PIL Image, list of PIL Images, or tensor [N, C, H, W]
            
        Returns:
            Tensor of shape [num_images, embedding_dim] with L2-normalized embeddings
            (dtype matches self.dtype)
        """
        # Handle different input types
        if isinstance(images, Image.Image):
            images = [images]
        elif isinstance(images, torch.Tensor):
            # Already preprocessed tensor - use directly
            if images.device != self.device:
                images = images.to(self.device)
            feats = self.model.get_image_features(pixel_values=images)
            normalized = self._l2_normalize(feats.to(self.dtype))
            return normalized.detach()
        
        # Process PIL images
        inputs = self.processor(
            images=images,
            return_tensors='pt'
        ).to(self.device)
        
        # Extract features
        feats = self.model.get_image_features(**inputs)  # [N, embedding_dim]
        
        # Normalize and detach (convert to specified dtype)
        normalized = self._l2_normalize(feats.to(self.dtype))
        
        return normalized.detach()
    
    @torch.no_grad()
    def compute_similarity(
        self,
        text_embeds: torch.Tensor,
        image_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cosine similarity between text and image embeddings.
        
        Args:
            text_embeds: [M, embedding_dim] normalized text embeddings
            image_embeds: [N, embedding_dim] normalized image embeddings
            
        Returns:
            Similarity matrix [M, N] with values in [-1, 1]
        """
        # Simple dot product since embeddings are L2-normalized
        return text_embeds @ image_embeds.T
    
    def forward(self, texts=None, images=None):
        """
        Forward pass - embed texts and/or images.
        
        Args:
            texts: Text(s) to embed (optional)
            images: Image(s) to embed (optional)
            
        Returns:
            Dictionary with 'text_embeds' and/or 'image_embeds'
        """
        result = {}
        
        if texts is not None:
            result['text_embeds'] = self.embed_text(texts)
        
        if images is not None:
            result['image_embeds'] = self.embed_images(images)
        
        return result

