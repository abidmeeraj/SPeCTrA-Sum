#!/usr/bin/env python3
"""
Multimodal Summarization Loss combining autoregressive and auxiliary objectives.

L_total = L_AR + λ₁·L_global + λ₂·L_VarDPP
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List
from .vardpp_loss import VarDPPLoss
from .siglip_teacher import SigLIPTeacher
from .global_alignment_loss import GlobalAlignmentLoss


class MultimodalSummarizationLoss(nn.Module):
    """
    Combined loss for multimodal summarization with VarDPP and global alignment.
    
    Implements:
    L_total = λ_AR * L_AR + λ_global * L_global + λ_vardpp * L_VarDPP
    
    Components:
    - L_AR: Standard causal language modeling loss (from model)
    - L_global: Image-text alignment via contrastive learning (decoder → SigLIP space)
    - L_VarDPP: Image selection with diversity and relevance
    """
    
    def __init__(
        self,
        lambda_ar: float = 1.0,
        lambda_global: float = 0.0,
        lambda_vardpp: float = 0.1,
        global_config: Optional[Dict] = None,
        vardpp_config: Optional[Dict] = None,
        siglip_model: str = "google/siglip-so400m-patch14-384",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        use_reference_summary: bool = True,
    ):
        """
        Initialize multimodal loss.
        
        Args:
            lambda_ar: Weight for autoregressive loss (from model)
            lambda_global: Weight for global alignment loss (0 to disable)
            lambda_vardpp: Weight for VarDPP loss (0 to disable)
            global_config: Configuration dict for global alignment parameters
            vardpp_config: Configuration dict for VarDPP parameters
            siglip_model: HuggingFace model ID for frozen SigLIP teacher
            device: Device for teacher model
            dtype: Data type for teacher model
            use_reference_summary: Use reference (True) or generated (False) summary
        """
        super().__init__()
        
        self.lambda_ar = lambda_ar
        self.lambda_global = lambda_global
        self.lambda_vardpp = lambda_vardpp
        self.use_reference_summary = use_reference_summary
        
        # VarDPP warmup configuration
        self.vardpp_warmup_steps = (vardpp_config or {}).get('warmup_steps', 0)
        self.vardpp_step_count = 0
        
        # Initialize SigLIP teacher if either VarDPP or global alignment is enabled
        # Check both lambda > 0 AND the explicit enable flag from config
        self.vardpp_enabled = lambda_vardpp > 0 and (vardpp_config or {}).get('enable', True)
        self.global_enabled = lambda_global > 0 and (global_config or {}).get('enable', True)
        
        if self.vardpp_enabled or self.global_enabled:
            # Load frozen SigLIP teacher (shared by both losses)
            self.siglip_teacher = SigLIPTeacher(
                model_id=siglip_model,
                device=device,
                dtype=dtype
            )
        else:
            self.siglip_teacher = None
        
        # Initialize VarDPP components if enabled
        if self.vardpp_enabled:
            vardpp_params = vardpp_config or {}
            self.vardpp_loss = VarDPPLoss(
                gamma=vardpp_params.get('gamma', 1.5),
                sigma=vardpp_params.get('sigma', 0.8),
                epsilon=vardpp_params.get('epsilon', 1e-5),
                mu=vardpp_params.get('mu', 2.0),
                alpha_cardinality=vardpp_params.get('alpha_cardinality', 0.5),
            )
            print(f"[MultimodalLoss] ✅ VarDPP enabled (λ={lambda_vardpp})")
        else:
            self.vardpp_loss = None
            vardpp_enable_flag = (vardpp_config or {}).get('enable', True)
            if lambda_vardpp > 0 and not vardpp_enable_flag:
                print(f"[MultimodalLoss] VarDPP disabled (enable=false, λ={lambda_vardpp})")
            else:
                print(f"[MultimodalLoss] VarDPP disabled (λ_vardpp=0)")
        
        # Initialize global alignment components if enabled
        if self.global_enabled:
            global_params = global_config or {}
            self.global_loss = GlobalAlignmentLoss(
                temperature_init=global_params.get('temperature', 0.03),  # Start small, as per user's design
                temperature_learnable=global_params.get('temperature_learnable', True),
                queue_size=global_params.get('negative_bank_size', 4096),
                embedding_dim=1152,  # SigLIP dimension
                device=device,
                dtype=dtype,  # Pass dtype for proper buffer initialization
                warmup_steps=global_params.get('warmup_steps', 100)  # Warmup to fill memory bank
            )
            print(f"[MultimodalLoss] ✅ Global alignment enabled (λ={lambda_global})")
            print(f"                  Queue size: {global_params.get('negative_bank_size', 4096)}, "
                  f"Temperature: {global_params.get('temperature', 0.03)} (learnable={global_params.get('temperature_learnable', True)})")
        else:
            self.global_loss = None
            global_enable_flag = (global_config or {}).get('enable', True)
            if lambda_global > 0 and not global_enable_flag:
                print(f"[MultimodalLoss] Global alignment disabled (enable=false, λ={lambda_global})")
            else:
                print(f"[MultimodalLoss] Global alignment disabled (λ_global=0)")
        
        print(f"[MultimodalLoss] Loss weights: λ_AR={lambda_ar}, λ_global={lambda_global}, λ_VarDPP={lambda_vardpp}")
    
    def forward(
        self,
        model_outputs,
        salience_logits: Optional[List[torch.Tensor]] = None,
        all_images_per_sample: Optional[List[List]] = None,
        reference_summaries: Optional[List[str]] = None,
        decoder_hidden_states: Optional[torch.Tensor] = None,
        decoder_adapter = None,
        return_diagnostics: bool = True
    ) -> Dict:
        """
        Compute combined multimodal loss.
        
        Args:
            model_outputs: Output from model.forward() containing 'loss' and 'logits'
            salience_logits: List of [K_i] tensors with image selection logits per sample
            all_images_per_sample: List of image lists per sample (PIL Images or tensors)
            reference_summaries: List of reference summary strings per sample
            decoder_hidden_states: Decoder hidden states [batch_size, seq_len, hidden_dim] for L_global
            decoder_adapter: The g_text adapter module (from model.decoder_adapter)
            return_diagnostics: If True, return detailed loss breakdown
            
        Returns:
            Dictionary containing:
            - 'loss': Total combined loss
            - 'loss_ar': Autoregressive loss component
            - 'loss_global': Global alignment loss component (if enabled)
            - 'loss_vardpp': VarDPP loss component (if enabled)
            - Additional diagnostics (if return_diagnostics=True)
        """
        # Extract autoregressive loss from model outputs
        if hasattr(model_outputs, 'loss'):
            loss_ar = model_outputs.loss
        elif isinstance(model_outputs, dict) and 'loss' in model_outputs:
            loss_ar = model_outputs['loss']
        else:
            raise ValueError("model_outputs must contain 'loss' field")
        
        # Start with AR loss
        total_loss = self.lambda_ar * loss_ar
        
        result = {
            'loss': total_loss,
            'loss_ar': loss_ar.item() if isinstance(loss_ar, torch.Tensor) else loss_ar,
        }
        
        # Add VarDPP loss if enabled and data is available
        if self.vardpp_enabled and salience_logits is not None and all_images_per_sample is not None:
            # Increment VarDPP step count for warmup tracking
            self.vardpp_step_count += 1
            
            # Check if we actually have images to process
            has_images = any(len(images) > 0 for images in all_images_per_sample if images is not None)
            
            if has_images and reference_summaries is not None:
                try:
                    vardpp_loss, vardpp_diagnostics = self._compute_vardpp_loss(
                        salience_logits=salience_logits,
                        all_images_per_sample=all_images_per_sample,
                        reference_summaries=reference_summaries,
                        return_diagnostics=return_diagnostics
                    )
                    
                    # Apply warmup scaling to VarDPP loss weight
                    if self.vardpp_warmup_steps > 0 and self.vardpp_step_count < self.vardpp_warmup_steps:
                        warmup_scale = self.vardpp_step_count / self.vardpp_warmup_steps
                        effective_lambda = self.lambda_vardpp * warmup_scale
                    else:
                        effective_lambda = self.lambda_vardpp
                    
                    # Add to total loss with (possibly scaled) lambda
                    total_loss = total_loss + effective_lambda * vardpp_loss
                    
                    # Update result
                    result['loss'] = total_loss
                    result['loss_vardpp'] = vardpp_loss.item()
                    
                    if return_diagnostics and vardpp_diagnostics:
                        result.update(vardpp_diagnostics)
                
                except Exception as e:
                    print(f"[MultimodalLoss] ⚠️ VarDPP computation failed: {e}")
                    # Continue with AR loss only
                    result['loss_vardpp'] = 0.0
                    if return_diagnostics:
                        result['vardpp_error'] = str(e)
            else:
                # No images in batch - skip VarDPP
                result['loss_vardpp'] = 0.0
        else:
            result['loss_vardpp'] = 0.0
        
        # Add global alignment loss if enabled and data is available
        if self.global_enabled and decoder_hidden_states is not None and decoder_adapter is not None and all_images_per_sample is not None:
            # Check if we have images to process
            has_images = any(len(images) > 0 for images in all_images_per_sample if images is not None)
            
            if has_images and reference_summaries is not None:
                try:
                    global_loss, global_diagnostics = self.compute_global_loss_with_adapter(
                        decoder_adapter=decoder_adapter,
                        decoder_hidden_states=decoder_hidden_states,
                        all_images_per_sample=all_images_per_sample,
                        reference_summaries=reference_summaries,
                        return_diagnostics=return_diagnostics
                    )
                    
                    # Add to total loss
                    total_loss = total_loss + self.lambda_global * global_loss
                    
                    # Update result
                    result['loss'] = total_loss
                    result['loss_global'] = global_loss.item()
                    
                    if return_diagnostics and global_diagnostics:
                        result.update(global_diagnostics)
                
                except Exception as e:
                    print(f"[MultimodalLoss] ⚠️ Global alignment computation failed: {e}")
                    import traceback
                    traceback.print_exc()
                    # Continue without global loss
                    result['loss_global'] = 0.0
                    if return_diagnostics:
                        result['global_error'] = str(e)
            else:
                # No images in batch - skip global alignment
                result['loss_global'] = 0.0
        else:
            result['loss_global'] = 0.0
        
        return result
    
    def _compute_vardpp_loss(
        self,
        salience_logits: List[torch.Tensor],
        all_images_per_sample: List[List],
        reference_summaries: List[str],
        return_diagnostics: bool = True
    ):
        """
        Compute VarDPP loss for batch.
        
        Args:
            salience_logits: List of [K_i] logits per sample
            all_images_per_sample: List of image lists per sample
            reference_summaries: List of reference summary strings
            return_diagnostics: Return detailed diagnostics
            
        Returns:
            loss: VarDPP loss
            diagnostics: Optional dictionary with loss breakdown
        """
        batch_size = len(salience_logits)
        
        # Embed reference summaries with frozen SigLIP
        text_embeddings = self.siglip_teacher.embed_text(reference_summaries)  # [batch_size, d]
        
        # Embed images per sample
        batch_image_embeddings = []
        for images in all_images_per_sample:
            if images is not None and len(images) > 0:
                image_embeds = self.siglip_teacher.embed_images(images)  # [K_i, d]
                batch_image_embeddings.append(image_embeds)
            else:
                # Empty sample - no images
                batch_image_embeddings.append(
                    torch.empty(0, self.siglip_teacher.embedding_dim, device=text_embeddings.device)
                )
        
        # Compute VarDPP loss
        vardpp_loss, diagnostics = self.vardpp_loss.compute_batch_loss(
            batch_student_logits=salience_logits,
            batch_text_embeddings=text_embeddings,
            batch_image_embeddings=batch_image_embeddings,
            return_diagnostics=return_diagnostics
        )
        
        return vardpp_loss, diagnostics
    
    def compute_global_loss_with_adapter(
        self,
        decoder_adapter,
        decoder_hidden_states: torch.Tensor,
        all_images_per_sample: List[List],
        reference_summaries: List[str],
        return_diagnostics: bool = True
    ):
        """
        Compute global alignment loss for batch.
        This method should be called from the trainer with access to decoder_adapter.
        
        Args:
            decoder_adapter: The g_text adapter to project decoder states to SigLIP space
            decoder_hidden_states: Decoder hidden states [batch_size, seq_len, hidden_dim]
            all_images_per_sample: List of image lists per sample
            reference_summaries: List of reference summary strings
            return_diagnostics: Return detailed diagnostics
            
        Returns:
            loss: Global alignment loss
            diagnostics: Optional dictionary with loss breakdown
        """
        batch_size = len(reference_summaries)
        
        # Project decoder hidden states to SigLIP space (student text)
        student_text_embeddings = decoder_adapter(decoder_hidden_states)  # [batch_size, d]
        
        # Embed reference summaries with frozen SigLIP (teacher text)
        teacher_text_embeddings = self.siglip_teacher.embed_text(reference_summaries)  # [batch_size, d]
        
        # Embed images per sample and aggregate (mean)
        batch_teacher_image_embeddings = []
        for images in all_images_per_sample:
            if images is not None and len(images) > 0:
                image_embeds = self.siglip_teacher.embed_images(images)  # [K_i, d]
                # Mean aggregation across images
                aggregated = image_embeds.mean(dim=0, keepdim=True)  # [1, d]
                batch_teacher_image_embeddings.append(aggregated)
            else:
                # No images - use zero embedding
                batch_teacher_image_embeddings.append(
                    torch.zeros(1, self.siglip_teacher.embedding_dim, 
                              device=teacher_text_embeddings.device,
                              dtype=teacher_text_embeddings.dtype)
                )
        
        # Stack to [batch_size, d]
        teacher_image_embeddings = torch.cat(batch_teacher_image_embeddings, dim=0)
        
        # Compute global alignment loss using the dual memory bank
        global_loss, diagnostics = self.global_loss(
            student_text_emb=student_text_embeddings,
            teacher_text_emb=teacher_text_embeddings,
            teacher_image_emb=teacher_image_embeddings,
            return_diagnostics=return_diagnostics
        )
        
        return global_loss, diagnostics
    
    def get_config(self) -> Dict:
        """Get current loss configuration."""
        config = {
            'lambda_ar': self.lambda_ar,
            'lambda_global': self.lambda_global,
            'lambda_vardpp': self.lambda_vardpp,
            'global_enabled': self.global_enabled,
            'vardpp_enabled': self.vardpp_enabled,
            'use_reference_summary': self.use_reference_summary,
        }
        
        if self.global_enabled:
            config['global_params'] = {
                'temperature': self.global_loss.temperature.item() if hasattr(self.global_loss.temperature, 'item') else self.global_loss.temperature,
                'queue_size': self.global_loss.negative_bank.queue_size,
            }
        
        if self.vardpp_enabled:
            config['vardpp_params'] = {
                'gamma': self.vardpp_loss.gamma,
                'sigma': self.vardpp_loss.sigma,
                'epsilon': self.vardpp_loss.epsilon,
                'mu': self.vardpp_loss.mu,
                'alpha_cardinality': self.vardpp_loss.alpha_cardinality,
            }
        
        return config
    
    def set_global_step_count(self, step_count: int):
        """
        Set global alignment loss step count for checkpoint resume.
        
        This prevents the warmup period from restarting when resuming training,
        which would cause loss_global=0 for the first warmup_steps after resume.
        
        Args:
            step_count: The training step count to restore
        """
        if self.global_enabled and self.global_loss is not None:
            self.global_loss.set_step_count(step_count)
        
        # Also restore VarDPP step count for warmup
        if self.vardpp_enabled:
            self.vardpp_step_count = step_count
            if self.vardpp_warmup_steps > 0:
                print(f"[MultimodalLoss] VarDPP step count restored to {step_count} (warmup: {self.vardpp_warmup_steps})")
    
    def get_global_step_count(self) -> int:
        """Get current global alignment step count."""
        if self.global_enabled and self.global_loss is not None:
            return self.global_loss.step_count
        return 0
    
    def get_vardpp_step_count(self) -> int:
        """Get current VarDPP step count."""
        return self.vardpp_step_count

