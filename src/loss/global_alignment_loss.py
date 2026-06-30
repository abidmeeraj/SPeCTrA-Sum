#!/usr/bin/env python3
"""
Global Summary-Image Alignment Loss (L_global^sig).

Implements SigLIP-style pairwise BCE loss for aligning decoder representations
with image embeddings using contrastive learning with memory bank negatives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from .decoder_adapter import DualNegativeMemoryBank


class GlobalAlignmentLoss(nn.Module):
    """
    Global image-text alignment loss using SigLIP-style contrastive learning.
    
    Loss formula (from Loss_Function.tex, lines 70-77):
        L_global^sig = -log σ(z(t_stu, v_sig(a)))                    [positive]
                       - (1/|S|) Σ_j log(1 - σ(z(t_stu, v_sig(j))))  [text-image negatives]
                       - (1/|S|) Σ_j log(1 - σ(z(t_sig(j), v_sig(a)))) [image-text negatives]
    
    where z(x, y) = (1/τ) · x^T y with temperature τ.
    
    Uses memory bank for negatives to support small batch sizes (e.g., batch_size=1).
    """
    
    def __init__(
        self,
        temperature_init: float = 0.07,
        temperature_learnable: bool = True,
        queue_size: int = 4096,
        embedding_dim: int = 1152,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        warmup_steps: int = 0
    ):
        """
        Initialize global alignment loss.
        
        Args:
            temperature_init: Initial temperature value (τ) for scaling similarities
            temperature_learnable: If True, temperature is a learnable parameter
            queue_size: Size of memory bank for negatives
            embedding_dim: Dimension of embeddings (1152 for SigLIP)
            device: Device for memory bank
            dtype: Data type for memory bank and temperature
            warmup_steps: Number of steps to fill memory bank before computing loss
        """
        super().__init__()
        
        # Temperature parameter (initialized with correct dtype)
        if temperature_learnable:
            # Log-parameterization for numerical stability
            self.log_temperature = nn.Parameter(
                torch.tensor(float(torch.log(torch.tensor(temperature_init))), dtype=dtype)
            )
        else:
            self.register_buffer(
                'log_temperature',
                torch.tensor(float(torch.log(torch.tensor(temperature_init))), dtype=dtype)
            )
        
        self.temperature_learnable = temperature_learnable
        self.queue_size = queue_size
        self.warmup_steps = warmup_steps
        self.step_count = 0
        
        # Initialize dual memory bank for negatives
        self.negative_bank = DualNegativeMemoryBank(
            queue_size=queue_size,
            embedding_dim=embedding_dim,
            device=device,
            dtype=dtype
        )
        
        print(f"[GlobalAlignmentLoss] Initialized:")
        print(f"   - Temperature: {temperature_init:.4f} ({'learnable' if temperature_learnable else 'fixed'})")
        print(f"   - Queue size: {queue_size}")
        print(f"   - Warmup steps: {warmup_steps}")
    
    @property
    def temperature(self) -> torch.Tensor:
        """Get current temperature value."""
        return torch.exp(self.log_temperature)
    
    def forward(
        self,
        student_text_emb: torch.Tensor,
        teacher_text_emb: torch.Tensor,
        teacher_image_emb: torch.Tensor,
        return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Compute global alignment loss.
        
        Args:
            student_text_emb: [batch_size, embedding_dim] from decoder adapter (t_stu)
            teacher_text_emb: [batch_size, embedding_dim] from SigLIP text encoder (t_sig)
            teacher_image_emb: [batch_size, embedding_dim] from SigLIP image encoder (v_sig)
            return_diagnostics: If True, return diagnostic information
        
        Returns:
            loss: Scalar global alignment loss
            diagnostics: Optional dictionary with loss components and metrics
        """
        batch_size = student_text_emb.shape[0]
        
        # Increment step count
        self.step_count += 1
        
        # Check if we're still in warmup (filling memory bank)
        if self.step_count <= self.warmup_steps:
            # Just fill the bank, return zero loss
            self.negative_bank.enqueue_dequeue(teacher_image_emb, teacher_text_emb)
            
            if return_diagnostics:
                return torch.tensor(0.0, device=student_text_emb.device), {
                    'loss_global_positive': 0.0,
                    'loss_global_neg_img': 0.0,
                    'loss_global_neg_text': 0.0,
                    'global_temperature': self.temperature.item(),
                    'global_queue_size': self.negative_bank.size(),
                    'global_warmup_progress': self.step_count / max(self.warmup_steps, 1)
                }
            return torch.tensor(0.0, device=student_text_emb.device), None
        
        # Get temperature (with minimum bound for numerical stability)
        tau = torch.clamp(self.temperature, min=0.01)
        
        # Get negative embeddings from memory bank
        neg_images = self.negative_bank.get_negative_images()  # [queue_size, emb_dim]
        neg_texts = self.negative_bank.get_negative_texts()    # [queue_size, emb_dim]
        effective_queue_size = self.negative_bank.size()
        
        # Ensure negative embeddings are on the same device/dtype as input tensors
        # This handles cases where the model was moved after initialization
        neg_images = neg_images.to(device=student_text_emb.device, dtype=student_text_emb.dtype)
        neg_texts = neg_texts.to(device=student_text_emb.device, dtype=student_text_emb.dtype)
        
        # NUMERICAL STABILITY FIX:
        # Instead of -log(sigmoid(x)) which can produce NaN when x is large negative,
        # use -F.logsigmoid(x) which is numerically stable.
        # Instead of -log(1 - sigmoid(x)) which can produce NaN when x is large positive,
        # use -F.logsigmoid(-x) since log(1 - sigmoid(x)) = log(sigmoid(-x)) = logsigmoid(-x)
        
        # Clamp similarities to prevent extreme values that could cause instability
        # even with logsigmoid (extreme values can still cause gradient issues)
        sim_clamp = 50.0  # Prevents extreme similarity scores
        
        # 1. POSITIVE PAIR: (t_stu, v_sig) - student text with current images
        pos_sim = (student_text_emb * teacher_image_emb).sum(dim=1) / tau  # [batch_size]
        pos_sim = torch.clamp(pos_sim, min=-sim_clamp, max=sim_clamp)
        # -log(sigmoid(x)) = softplus(-x) = -logsigmoid(x)
        pos_loss = (-F.logsigmoid(pos_sim)).mean()
        
        # 2. NEGATIVE PAIRS (Type 1): (t_stu, v_sig(j)) - student text with negative images
        # [batch_size, queue_size]
        neg_img_sim = (student_text_emb @ neg_images.T) / tau
        neg_img_sim = torch.clamp(neg_img_sim, min=-sim_clamp, max=sim_clamp)
        # -log(1 - sigmoid(x)) = -log(sigmoid(-x)) = -logsigmoid(-x)
        neg_img_loss = (-F.logsigmoid(-neg_img_sim)).mean()
        
        # 3. NEGATIVE PAIRS (Type 2): (t_sig(j), v_sig) - negative texts with current image
        # [batch_size, queue_size]
        neg_text_sim = (teacher_image_emb @ neg_texts.T) / tau
        neg_text_sim = torch.clamp(neg_text_sim, min=-sim_clamp, max=sim_clamp)
        # -log(1 - sigmoid(x)) = -log(sigmoid(-x)) = -logsigmoid(-x)
        neg_text_loss = (-F.logsigmoid(-neg_text_sim)).mean()
        
        # Total loss (as per document formula)
        total_loss = pos_loss + neg_img_loss + neg_text_loss
        
        # Final safety check - if loss is NaN/Inf, return zero loss with warning
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"[WARNING] GlobalAlignmentLoss: NaN/Inf detected, returning zero loss")
            print(f"  pos_sim range: [{pos_sim.min().item():.4f}, {pos_sim.max().item():.4f}]")
            print(f"  neg_img_sim range: [{neg_img_sim.min().item():.4f}, {neg_img_sim.max().item():.4f}]")
            print(f"  neg_text_sim range: [{neg_text_sim.min().item():.4f}, {neg_text_sim.max().item():.4f}]")
            total_loss = torch.tensor(0.0, device=student_text_emb.device, dtype=student_text_emb.dtype, requires_grad=True)
        
        # Update memory bank with current embeddings (detached - no gradients!)
        self.negative_bank.enqueue_dequeue(teacher_image_emb, teacher_text_emb)
        
        # Compile diagnostics
        if return_diagnostics:
            diagnostics = {
                'loss_global_positive': pos_loss.item(),
                'loss_global_neg_img': neg_img_loss.item(),
                'loss_global_neg_text': neg_text_loss.item(),
                'global_temperature': tau.item(),
                'global_queue_size': effective_queue_size,
                'global_pos_sim_mean': pos_sim.mean().item(),
                'global_neg_img_sim_mean': neg_img_sim.mean().item(),
                'global_neg_text_sim_mean': neg_text_sim.mean().item(),
            }
            return total_loss, diagnostics
        
        return total_loss, None
    
    def compute_batch_loss(
        self,
        batch_student_text_embs: torch.Tensor,
        batch_teacher_text_embs: torch.Tensor,
        batch_teacher_image_embs: torch.Tensor,
        return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Compute loss for a batch (handles multiple samples).
        
        For consistency with VarDPP loss interface.
        
        Args:
            batch_student_text_embs: [batch_size, embedding_dim]
            batch_teacher_text_embs: [batch_size, embedding_dim]
            batch_teacher_image_embs: [batch_size, embedding_dim]
            return_diagnostics: If True, return diagnostics
        
        Returns:
            loss: Scalar loss
            diagnostics: Optional diagnostics dict
        """
        return self.forward(
            student_text_emb=batch_student_text_embs,
            teacher_text_emb=batch_teacher_text_embs,
            teacher_image_emb=batch_teacher_image_embs,
            return_diagnostics=return_diagnostics
        )
    
    def reset_bank(self):
        """Reset memory bank (useful for validation/new epoch)."""
        self.negative_bank.reset()
        self.step_count = 0
    
    def get_config(self) -> Dict:
        """Get loss configuration."""
        return {
            'temperature': self.temperature.item(),
            'temperature_learnable': self.temperature_learnable,
            'queue_size': self.queue_size,
            'warmup_steps': self.warmup_steps,
            'step_count': self.step_count,
            'effective_queue_size': self.negative_bank.size()
        }
    
    def set_step_count(self, step_count: int):
        """
        Set step count for checkpoint resume.
        
        This allows restoring the warmup state when resuming from a checkpoint,
        preventing the warmup period from restarting unnecessarily.
        
        Args:
            step_count: The step count to restore
        """
        self.step_count = step_count
        print(f"[GlobalAlignmentLoss] Step count restored to {step_count} (warmup: {self.warmup_steps})")
    
    def get_state_dict(self) -> Dict:
        """
        Get state dict for checkpointing.
        
        Returns:
            State dict containing step_count and memory bank state
        """
        return {
            'step_count': self.step_count,
            'memory_bank_images': self.negative_bank.get_negative_images().cpu(),
            'memory_bank_texts': self.negative_bank.get_negative_texts().cpu(),
            'memory_bank_ptr': self.negative_bank.ptr if hasattr(self.negative_bank, 'ptr') else 0
        }
    
    def load_state_dict_custom(self, state_dict: Dict):
        """
        Load state dict from checkpoint.
        
        Args:
            state_dict: State dict from get_state_dict()
        """
        if 'step_count' in state_dict:
            self.step_count = state_dict['step_count']
            print(f"[GlobalAlignmentLoss] Restored step_count={self.step_count}")

