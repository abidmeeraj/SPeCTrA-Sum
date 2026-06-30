#!/usr/bin/env python3
"""
VarDPP Loss for diverse image selection in multimodal summarization.

Implements the variance-based Determinantal Point Process loss that encourages
selecting relevant and diverse images based on a teacher DPP distribution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from .vardpp_components import compute_vardpp_teacher_targets


class VarDPPLoss(nn.Module):
    """
    VarDPP loss for image selection with diversity and relevance.
    
    Loss = L_BCE + α * L_cardinality
    
    where:
    - L_BCE: Binary cross-entropy between student predictions and DPP teacher targets
    - L_cardinality: Regularization to match expected image count
    """
    
    def __init__(
        self,
        gamma: float = 1.5,
        sigma: float = 0.8,
        epsilon: float = 1e-5,
        mu: float = 2.0,
        alpha_cardinality: float = 0.5,
    ):
        """
        Initialize VarDPP loss.
        
        Args:
            gamma: Quality scaling for relevance (q_i = exp(γ * r_i))
            sigma: RBF kernel bandwidth for diversity
            epsilon: Numerical stability for kernel matrix
            mu: Target expected number of images (0-3 typical)
            alpha_cardinality: Weight for cardinality regularization
        """
        super().__init__()
        
        self.gamma = gamma
        self.sigma = sigma
        self.epsilon = epsilon
        self.mu = mu
        self.alpha_cardinality = alpha_cardinality
        
        print(f"[VarDPPLoss] Initialized with γ={gamma}, σ={sigma}, μ={mu}, α={alpha_cardinality}")
    
    def compute_bce_loss(
        self,
        student_logits: torch.Tensor,
        teacher_probs: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute stable binary cross-entropy loss.
        
        BCE = (1/K) Σ_i [softplus(z_i) - π_i * z_i]
        
        This formulation is numerically stable and avoids log(0).
        
        Args:
            student_logits: [K] predicted logits z_i
            teacher_probs: [K] teacher target probabilities π_i
            
        Returns:
            Scalar BCE loss
        """
        # Stable BCE using softplus: log(1 + exp(x)) - target * x
        bce = F.softplus(student_logits) - teacher_probs * student_logits
        return bce.mean()
    
    def compute_cardinality_loss(
        self,
        student_logits: torch.Tensor,
        target_mu: float
    ) -> torch.Tensor:
        """
        Compute cardinality regularization loss.
        
        L_card = α * (μ_predicted - μ_target)²
        
        where μ_predicted = Σ_i σ(z_i)
        
        Args:
            student_logits: [K] predicted logits
            target_mu: Target expected count
            
        Returns:
            Scalar cardinality loss
        """
        # Predicted count: sum of probabilities
        predicted_mu = torch.sigmoid(student_logits).sum()
        
        # Squared difference
        card_loss = self.alpha_cardinality * (predicted_mu - target_mu) ** 2
        
        return card_loss
    
    def forward(
        self,
        student_logits: torch.Tensor,
        text_embedding: torch.Tensor,
        image_embeddings: torch.Tensor,
        return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Compute VarDPP loss.
        
        Args:
            student_logits: [K] predicted selection logits from salience head
            text_embedding: [embedding_dim] L2-normalized summary text embedding
            image_embeddings: [K, embedding_dim] L2-normalized image embeddings
            return_diagnostics: If True, return diagnostic information
            
        Returns:
            loss: Scalar VarDPP loss
            diagnostics: Optional dictionary with loss components and metrics
        """
        K = len(student_logits)
        
        # Handle edge case: no images
        if K == 0:
            if return_diagnostics:
                return torch.tensor(0.0, device=student_logits.device), {
                    'loss_vardpp_bce': 0.0,
                    'loss_vardpp_cardinality': 0.0,
                    'vardpp_predicted_mu': 0.0,
                    'vardpp_target_mu': self.mu,
                    'vardpp_t_value': 0.0,
                    'num_images': 0
                }
            return torch.tensor(0.0, device=student_logits.device), None
        
        # Fix 5: Adaptive cardinality target - can't select more images than available
        effective_mu = min(K, self.mu)
        
        # Compute teacher target probabilities using DPP with adaptive target
        teacher_probs, dpp_info = compute_vardpp_teacher_targets(
            text_embedding=text_embedding,
            image_embeddings=image_embeddings,
            target_mu=effective_mu,  # Use adaptive target
            gamma=self.gamma,
            sigma=self.sigma,
            epsilon=self.epsilon
        )
        
        # Compute BCE loss
        bce_loss = self.compute_bce_loss(student_logits, teacher_probs)
        
        # Compute cardinality loss with adaptive target
        cardinality_loss = self.compute_cardinality_loss(student_logits, effective_mu)
        
        # Total VarDPP loss
        total_loss = bce_loss + cardinality_loss
        
        # Fix 3: Normalize by number of images for scale-invariance
        # This ensures samples with different image counts contribute equally
        total_loss = total_loss / K
        
        # Use soft scaling instead of hard capping to preserve gradient information
        # This applies a smooth scaling that reduces extreme values while maintaining gradients
        # For loss < 10: nearly unchanged; for loss > 10: gradually scaled down
        # Note: After normalization by K, this threshold is rarely hit
        loss_threshold = 10.0
        if total_loss > loss_threshold:
            # Soft scaling: loss_scaled = threshold + log(1 + loss - threshold)
            # This preserves gradient flow while preventing extreme values
            total_loss = loss_threshold + torch.log(1.0 + total_loss - loss_threshold)
        
        # Compile diagnostics
        if return_diagnostics:
            predicted_mu = torch.sigmoid(student_logits).sum().item()
            
            diagnostics = {
                'loss_vardpp_bce': bce_loss.item(),
                'loss_vardpp_cardinality': cardinality_loss.item(),
                'vardpp_predicted_mu': predicted_mu,
                'vardpp_target_mu': effective_mu,  # Report adaptive target, not fixed mu
                'vardpp_config_mu': self.mu,  # Original config value for reference
                'vardpp_t_value': dpp_info.get('t', 0.0),
                'vardpp_trace_K': dpp_info.get('trace_K', 0.0),
                'vardpp_mean_relevance': dpp_info.get('mean_relevance', 0.0),
                'vardpp_mean_similarity': dpp_info.get('mean_similarity', 0.0),
                'num_images': K,
                'teacher_probs_mean': teacher_probs.mean().item(),
                'teacher_probs_max': teacher_probs.max().item(),
                'student_probs_mean': torch.sigmoid(student_logits).mean().item(),
                'teacher_probs': teacher_probs,  # Keep tensor for prediction saving
            }
            
            return total_loss, diagnostics
        
        return total_loss, None
    
    def compute_batch_loss(
        self,
        batch_student_logits: list,
        batch_text_embeddings: torch.Tensor,
        batch_image_embeddings: list,
        return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Compute VarDPP loss for a batch of samples.
        
        Args:
            batch_student_logits: List of [K_i] logits per sample
            batch_text_embeddings: [batch_size, embedding_dim] text embeddings
            batch_image_embeddings: List of [K_i, embedding_dim] image embeddings per sample
            return_diagnostics: If True, return aggregated diagnostics
            
        Returns:
            loss: Averaged VarDPP loss across batch
            diagnostics: Optional aggregated diagnostics
        """
        batch_size = len(batch_student_logits)
        
        if batch_size == 0:
            return torch.tensor(0.0), None
        
        losses = []
        all_diagnostics = [] if return_diagnostics else None
        
        for i in range(batch_size):
            student_logits = batch_student_logits[i]
            text_embedding = batch_text_embeddings[i]
            image_embeddings = batch_image_embeddings[i]
            
            loss, diagnostics = self.forward(
                student_logits=student_logits,
                text_embedding=text_embedding,
                image_embeddings=image_embeddings,
                return_diagnostics=return_diagnostics
            )
            
            losses.append(loss)
            if return_diagnostics:
                all_diagnostics.append(diagnostics)
        
        # Average loss across batch
        avg_loss = torch.stack(losses).mean()
        
        # Aggregate diagnostics
        if return_diagnostics and all_diagnostics:
            aggregated = {}
            teacher_probs_list = []
            
            for key in all_diagnostics[0].keys():
                if key == 'teacher_probs':
                    # Collect all teacher_probs tensors for prediction saving
                    teacher_probs_list = [d[key] for d in all_diagnostics]
                else:
                    # Average scalar metrics
                    values = [d[key] for d in all_diagnostics]
                    aggregated[key] = sum(values) / len(values)
            
            # Add teacher_probs list (not averaged, keep per-sample)
            if teacher_probs_list:
                aggregated['teacher_probs'] = teacher_probs_list
            
            return avg_loss, aggregated
        
        return avg_loss, None

