#!/usr/bin/env python3
"""
Components for VarDPP loss computation:
- ImageSalienceHead: Predicts per-image selection probabilities
- DPP kernel computation utilities
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import numpy as np
from scipy.optimize import bisect


class ImageSalienceHead(nn.Module):
    """
    Predicts per-image salience scores (logits) for VarDPP image selection.
    
    This head takes image embeddings from SigLIP and outputs a scalar logit
    per image indicating how likely it should be selected. The architecture
    naturally handles variable numbers of images since it operates per-image.
    """
    
    def __init__(
        self,
        image_feature_dim: int = 1152,  # SigLIP-SO400M embedding dim
        hidden_dim: int = 512,
        dropout: float = 0.1
    ):
        """
        Initialize salience prediction head.
        
        Args:
            image_feature_dim: Dimension of input image embeddings from SigLIP
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability for regularization
        """
        super().__init__()
        
        self.projector = nn.Sequential(
            nn.Linear(image_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)  # Single logit per image
        )
        
        # Initialize with appropriate values for effective learning
        self._init_weights()
    
    def _init_weights(self):
        """
        Initialize weights for effective gradient flow and learning.
        
        Previous issue: gain=0.02 with zero bias caused outputs ≈ 0, 
        leading to sigmoid(0) = 0.5 and near-zero effective updates.
        
        Fix: Use standard gain and initialize output bias slightly positive
        to break symmetry and encourage learning.
        """
        for module in self.projector.modules():
            if isinstance(module, nn.Linear):
                # Use higher gain for meaningful initial outputs
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    # For the output layer (out_features=1), use small positive bias
                    # This shifts initial probabilities away from 0.5
                    if module.out_features == 1:
                        nn.init.constant_(module.bias, 0.1)
                    else:
                        nn.init.zeros_(module.bias)
    
    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Predict salience logits for images.
        
        Args:
            image_features: [num_images, image_feature_dim] L2-normalized SigLIP embeddings
            
        Returns:
            logits: [num_images] scalar logit per image
        """
        # Project to logits and squeeze last dimension
        logits = self.projector(image_features).squeeze(-1)  # [num_images]
        
        return logits


class DPPKernelComputer:
    """
    Computes DPP kernel matrices and marginal inclusion probabilities.
    
    Implements the variance-based DPP (VarDPP) formulation from the paper:
    1. Build quality × diversity kernel L
    2. Solve for scale parameter t to match expected count μ
    3. Compute marginal inclusion probabilities π_i for each image
    """
    
    @staticmethod
    def compute_quality_diversity_kernel(
        text_image_relevance: torch.Tensor,
        image_image_similarity: torch.Tensor,
        gamma: float = 1.5,
        sigma: float = 0.8,
        epsilon: float = 1e-5
    ) -> torch.Tensor:
        """
        Compute quality × diversity kernel L using RBF kernel.
        
        L = Q^{1/2} κ Q^{1/2} + εI
        
        where:
        - Q = diag(q_1, ..., q_K) with q_i = exp(γ * r_i)
        - κ_{ij} = exp(-D²_{ij} / (2σ²)) with D²_{ij} = 2(1 - s_{ij})
        
        Args:
            text_image_relevance: [K] cosine similarity between text and each image
            image_image_similarity: [K, K] pairwise cosine similarity between images
            gamma: Quality scaling parameter (higher = more weight on relevance)
            sigma: RBF kernel bandwidth (controls diversity penalty)
            epsilon: Numerical stability term
            
        Returns:
            L: [K, K] PSD kernel matrix
        """
        K = len(text_image_relevance)
        device = text_image_relevance.device
        dtype = text_image_relevance.dtype
        
        # NUMERICAL STABILITY: Clamp relevance to prevent exp overflow
        # With gamma=2.0 and relevance close to 1.0, exp(2*1) = 7.39 is fine
        # but we clamp to prevent edge cases with very high relevance
        clamped_relevance = torch.clamp(text_image_relevance, min=-10.0, max=10.0)
        
        # Step 1: Compute quality weights q_i = exp(γ * r_i)
        # Clamp the exponent to prevent overflow (exp(20) ≈ 5e8, exp(30) ≈ 1e13 which is too large)
        quality_exponent = torch.clamp(gamma * clamped_relevance, min=-20.0, max=20.0)
        quality = torch.exp(quality_exponent)  # [K]
        
        # NUMERICAL STABILITY: Ensure quality is not too small or too large
        quality = torch.clamp(quality, min=1e-6, max=1e6)
        Q_sqrt = torch.diag(torch.sqrt(quality))  # [K, K]
        
        # Step 2: Compute diversity kernel using RBF of Euclidean distance
        # D²_{ij} = 2(1 - s_{ij}) for normalized vectors
        # Clamp similarity to valid range [-1, 1] for cosine similarity
        clamped_similarity = torch.clamp(image_image_similarity, min=-1.0, max=1.0)
        D_squared = 2.0 * (1.0 - clamped_similarity)  # [K, K]
        
        # NUMERICAL STABILITY: Ensure D_squared is non-negative
        D_squared = torch.clamp(D_squared, min=0.0)
        
        # RBF kernel: κ_{ij} = exp(-D²_{ij} / (2σ²))
        kappa = torch.exp(-D_squared / (2.0 * sigma ** 2))  # [K, K]
        
        # Ensure diagonal is exactly 1.0 (self-similarity)
        kappa.fill_diagonal_(1.0)
        
        # Step 3: Combine quality and diversity: L = Q^{1/2} κ Q^{1/2} + εI
        L = Q_sqrt @ kappa @ Q_sqrt  # [K, K]
        L = L + epsilon * torch.eye(K, device=device, dtype=dtype)  # Add stability term
        
        return L
    
    @staticmethod
    def solve_for_scale_parameter(
        L_eigenvalues: torch.Tensor,
        target_mu: float,
        max_iter: int = 30,
        tolerance: float = 1e-6
    ) -> float:
        """
        Solve for scale parameter t such that tr(K(t)) = μ.
        
        K(t) = tL(I + tL)^{-1} has trace: Σ_ℓ (tλ_ℓ)/(1 + tλ_ℓ)
        
        We use bisection to find t where this trace equals μ.
        
        Args:
            L_eigenvalues: [K] eigenvalues of L (all >= 0)
            target_mu: Target expected count μ
            max_iter: Maximum bisection iterations
            tolerance: Convergence tolerance
            
        Returns:
            t: Scale parameter
        """
        # Convert to float32 if BFloat16 (numpy doesn't support BFloat16)
        eigenvalues_tensor = L_eigenvalues.float() if L_eigenvalues.dtype == torch.bfloat16 else L_eigenvalues
        eigenvalues = eigenvalues_tensor.cpu().numpy()
        
        # Function to compute trace as a function of t
        def trace_K(t):
            if t <= 0:
                return 0.0
            return np.sum((t * eigenvalues) / (1.0 + t * eigenvalues))
        
        # Bisection bounds
        # Lower bound: t = 0 gives trace = 0
        # Upper bound: as t → ∞, trace → sum(eigenvalues)
        t_min = 0.0
        t_max = 100.0  # Large enough upper bound
        
        # Check if target is achievable
        max_trace = trace_K(t_max)
        if target_mu >= max_trace:
            # Target is at or beyond maximum, use large t
            return t_max
        
        if target_mu <= 0:
            # Target is zero or negative, return small t
            return 1e-6
        
        # Bisection to find t where trace_K(t) = target_mu
        try:
            t_solution = bisect(
                lambda t: trace_K(t) - target_mu,
                t_min,
                t_max,
                maxiter=max_iter,
                xtol=tolerance
            )
        except ValueError:
            # Bisection failed, return a reasonable default
            t_solution = 1.0
        
        return float(t_solution)
    
    @staticmethod
    def compute_marginal_probabilities(
        L: torch.Tensor,
        target_mu: float
    ) -> Tuple[torch.Tensor, float]:
        """
        Compute per-image marginal inclusion probabilities π_i.
        
        π_i = Σ_ℓ α_ℓ U²_{iℓ} where α_ℓ = (tλ_ℓ)/(1 + tλ_ℓ)
        
        Args:
            L: [K, K] quality-diversity kernel
            target_mu: Target expected count
            
        Returns:
            pi: [K] marginal probabilities (sum to μ)
            t: Solved scale parameter
        """
        K = L.shape[0]
        device = L.device
        original_dtype = L.dtype
        
        # Convert to float32 for eigendecomposition (linalg.eigh doesn't support bfloat16 on CUDA)
        L_float32 = L.float() if L.dtype == torch.bfloat16 else L
        
        # Eigendecomposition: L = U Λ U^T
        eigenvalues, eigenvectors = torch.linalg.eigh(L_float32)  # [K], [K, K]
        
        # Ensure non-negative (numerical stability)
        eigenvalues = torch.clamp(eigenvalues, min=0.0)
        
        # Solve for t
        t = DPPKernelComputer.solve_for_scale_parameter(
            eigenvalues, target_mu
        )
        
        # Compute α_ℓ = (tλ_ℓ)/(1 + tλ_ℓ)
        alpha = (t * eigenvalues) / (1.0 + t * eigenvalues)  # [K]
        
        # Compute π_i = Σ_ℓ α_ℓ U²_{iℓ}
        U_squared = eigenvectors ** 2  # [K, K]
        pi = (U_squared @ alpha)  # [K]
        
        # Ensure π_i ∈ [0, 1] (numerical stability)
        pi = torch.clamp(pi, min=0.0, max=1.0)
        
        # Convert back to original dtype if needed
        if original_dtype == torch.bfloat16:
            pi = pi.to(original_dtype)
        
        return pi, t


def compute_vardpp_teacher_targets(
    text_embedding: torch.Tensor,
    image_embeddings: torch.Tensor,
    target_mu: float = 2.0,
    gamma: float = 1.5,
    sigma: float = 0.8,
    epsilon: float = 1e-5
) -> Tuple[torch.Tensor, dict]:
    """
    Compute VarDPP teacher target probabilities for images.
    
    This is the main function that orchestrates the DPP computation:
    1. Compute text-image relevance
    2. Compute image-image similarity
    3. Build quality-diversity kernel
    4. Solve for marginal probabilities
    
    Args:
        text_embedding: [embedding_dim] normalized text embedding
        image_embeddings: [K, embedding_dim] normalized image embeddings
        target_mu: Expected number of images to select
        gamma: Quality scaling parameter
        sigma: RBF kernel bandwidth
        epsilon: Numerical stability term
        
    Returns:
        pi: [K] teacher target probabilities for each image
        info: Dictionary with diagnostic information
    """
    K = image_embeddings.shape[0]
    
    # Handle edge cases
    if K == 0:
        return torch.tensor([], device=image_embeddings.device), {}
    
    if K == 1:
        # Single image: probability = min(1, target_mu)
        pi = torch.tensor([min(1.0, target_mu)], device=image_embeddings.device)
        return pi, {'t': 1.0, 'trace_K': pi.sum().item()}
    
    # Compute relevance: r_i = text^T · image_i
    relevance = text_embedding @ image_embeddings.T  # [K]
    
    # Compute similarity: S_{ij} = image_i^T · image_j
    similarity = image_embeddings @ image_embeddings.T  # [K, K]
    
    # Build quality-diversity kernel
    L = DPPKernelComputer.compute_quality_diversity_kernel(
        relevance, similarity, gamma, sigma, epsilon
    )
    
    # Compute marginal probabilities
    pi, t = DPPKernelComputer.compute_marginal_probabilities(L, target_mu)
    
    # Diagnostic info
    info = {
        't': t,
        'trace_K': pi.sum().item(),
        'mean_relevance': relevance.mean().item(),
        'mean_similarity': similarity.mean().item(),
    }
    
    return pi, info

