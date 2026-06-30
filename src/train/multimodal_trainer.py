#!/usr/bin/env python3
"""
Custom trainer for multimodal summarization with VarDPP loss.

Extends MemoryEfficientTrainer to integrate custom loss computation.
"""

import torch
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List, Any
from transformers.trainer import Trainer
from .memory_efficient_trainer import MemoryEfficientTrainer


def _get_trainable_module(model, module_name: str):
    """
    Get a trainable module from a potentially PEFT-wrapped model.
    
    When using PEFT with modules_to_save, modules can be accessed via different paths.
    This function tries multiple paths to find the correct module.
    
    Args:
        model: The model (potentially PEFT-wrapped)
        module_name: Name of the module (e.g., 'salience_head', 'decoder_adapter')
    
    Returns:
        The module if found, None otherwise
    """
    # Path 1: Direct attribute (for non-PEFT or PEFT modules_to_save at top level)
    if hasattr(model, module_name):
        module = getattr(model, module_name)
        if module is not None:
            return module
    
    # Path 2: Through PEFT's base_model.model (common for modules_to_save)
    if hasattr(model, 'base_model'):
        if hasattr(model.base_model, 'model'):
            base_model = model.base_model.model
            if hasattr(base_model, module_name):
                module = getattr(base_model, module_name)
                if module is not None:
                    return module
        # Path 3: Direct on base_model
        if hasattr(model.base_model, module_name):
            module = getattr(model.base_model, module_name)
            if module is not None:
                return module
    
    # Path 4: Search through named_modules (fallback)
    for name, module in model.named_modules():
        if name.endswith(module_name) or name == module_name:
            return module
    
    return None


class MultimodalSummarizationTrainer(MemoryEfficientTrainer):
    """
    Trainer for multimodal summarization with custom loss function.
    
    Integrates VarDPP loss for diverse image selection alongside
    standard autoregressive language modeling loss.
    """
    
    def __init__(
        self,
        multimodal_loss=None,
        vardpp_config=None,
        *args,
        **kwargs
    ):
        """
        Initialize multimodal trainer.
        
        Args:
            multimodal_loss: MultimodalSummarizationLoss instance (optional)
            vardpp_config: VarDPP configuration dict for prediction saving (optional)
            *args, **kwargs: Arguments for parent trainer
        """
        super().__init__(*args, **kwargs)
        self.multimodal_loss = multimodal_loss
        self.vardpp_config = vardpp_config or {}
        
        # Prediction saving configuration
        self.save_predictions = self.vardpp_config.get('save_predictions', False)
        self.save_predictions_samples = self.vardpp_config.get('save_predictions_samples', 10)
        self.collected_predictions = []
        
        # Fix 6: Loss EMA tracking for smooth monitoring
        # Alpha=0.99 gives ~100 step effective window
        self.loss_ema_alpha = 0.99
        self.loss_ema = {
            'loss_ar': None,
            'loss_vardpp': None,
            'loss_global': None,
            'total_loss': None
        }
        
        if self.multimodal_loss is not None:
            print(f"[MultimodalTrainer] ✅ Custom loss enabled")
            loss_config = self.multimodal_loss.get_config()
            print(f"   - λ_AR: {loss_config['lambda_ar']}")
            # Show actual enabled status (respecting both lambda > 0 AND enable flag)
            if loss_config.get('vardpp_enabled', False):
                print(f"   - λ_VarDPP: {loss_config['lambda_vardpp']} (ENABLED)")
            else:
                print(f"   - λ_VarDPP: {loss_config['lambda_vardpp']} (DISABLED)")
            if loss_config.get('global_enabled', False):
                print(f"   - λ_Global: {loss_config['lambda_global']} (ENABLED)")
            else:
                print(f"   - λ_Global: {loss_config['lambda_global']} (DISABLED)")
            if self.save_predictions and loss_config.get('vardpp_enabled', False):
                print(f"   - 💾 Prediction saving enabled (saving {self.save_predictions_samples} samples per eval)")
        else:
            print(f"[MultimodalTrainer] Using default causal LM loss")
    
    def _update_loss_ema(self, key: str, value: float):
        """
        Update exponential moving average for a loss component.
        
        Args:
            key: Loss component name (e.g., 'loss_ar', 'loss_vardpp')
            value: Current loss value
        """
        if value is None:
            return
        
        if self.loss_ema[key] is None:
            # Initialize EMA with first value
            self.loss_ema[key] = value
        else:
            # EMA update: ema = alpha * ema + (1 - alpha) * value
            self.loss_ema[key] = self.loss_ema_alpha * self.loss_ema[key] + (1 - self.loss_ema_alpha) * value
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute loss with VarDPP component if enabled.
        
        Args:
            model: The model
            inputs: Input batch dict
            return_outputs: Whether to return model outputs
            num_items_in_batch: Number of items in batch
            
        Returns:
            loss (and optionally outputs)
        """
        # If no custom loss, use parent's compute_loss
        if self.multimodal_loss is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        
        # Extract VarDPP-specific inputs
        all_images_per_sample = inputs.pop('all_images_per_sample', None)
        all_image_paths_per_sample = inputs.pop('all_image_paths_per_sample', None)
        reference_summaries = inputs.pop('reference_summaries', None)
        
        # Forward pass through model (request hidden states for global alignment)
        # Check if global alignment is enabled
        global_enabled = self.multimodal_loss.global_enabled if hasattr(self.multimodal_loss, 'global_enabled') else False
        if global_enabled:
            inputs['output_hidden_states'] = True
        
        outputs = model(**inputs)
        
        # Extract decoder hidden states for global alignment (if enabled)
        decoder_hidden_states = None
        decoder_adapter = None
        if global_enabled and hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            # Get the last layer's hidden states (for decoder)
            decoder_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_dim]
            
            # Get decoder adapter using helper function
            decoder_adapter = _get_trainable_module(model, 'decoder_adapter')
            
            # Debug: Verify decoder_adapter parameters have requires_grad=True (once per training run)
            if decoder_adapter is not None and not hasattr(self, '_decoder_adapter_verified'):
                param_count = sum(1 for p in decoder_adapter.parameters())
                trainable_count = sum(1 for p in decoder_adapter.parameters() if p.requires_grad)
                print(f"[DEBUG] Decoder adapter: {trainable_count}/{param_count} params with requires_grad=True")
                if trainable_count == 0:
                    print("[WARNING] No trainable parameters in decoder_adapter! Forcing requires_grad=True...")
                    for p in decoder_adapter.parameters():
                        p.requires_grad = True
                    trainable_count = sum(1 for p in decoder_adapter.parameters() if p.requires_grad)
                    print(f"[DEBUG] After fix: {trainable_count}/{param_count} params with requires_grad=True")
                self._decoder_adapter_verified = True
            
            # Ensure hidden states match decoder adapter's dtype
            # (Model outputs can be float32 even if model is bfloat16 due to mixed precision)
            if decoder_adapter is not None and decoder_hidden_states is not None:
                adapter_dtype = next(decoder_adapter.parameters()).dtype
                if decoder_hidden_states.dtype != adapter_dtype:
                    decoder_hidden_states = decoder_hidden_states.to(adapter_dtype)
        
        # Compute salience logits if model has salience head
        salience_logits = None
        salience_head = _get_trainable_module(model, 'salience_head')
        if salience_head is not None and all_images_per_sample is not None:
            # Debug: Verify salience_head parameters have requires_grad=True (once per training run)
            if not hasattr(self, '_salience_head_verified'):
                param_count = sum(1 for p in salience_head.parameters())
                trainable_count = sum(1 for p in salience_head.parameters() if p.requires_grad)
                print(f"[DEBUG] Salience head: {trainable_count}/{param_count} params with requires_grad=True")
                if trainable_count == 0:
                    print("[WARNING] No trainable parameters in salience_head! Forcing requires_grad=True...")
                    for p in salience_head.parameters():
                        p.requires_grad = True
                    trainable_count = sum(1 for p in salience_head.parameters() if p.requires_grad)
                    print(f"[DEBUG] After fix: {trainable_count}/{param_count} params with requires_grad=True")
                self._salience_head_verified = True
            
            # Embed images using SigLIP and predict salience
            salience_logits = []
            for images in all_images_per_sample:
                if images and len(images) > 0:
                    # Get SigLIP embeddings from loss module (these are detached)
                    image_embeds = self.multimodal_loss.siglip_teacher.embed_images(images)
                    # Predict logits - gradients flow through salience_head params even with detached input
                    logits = salience_head(image_embeds)
                    salience_logits.append(logits)
                else:
                    # No images - empty logits
                    salience_logits.append(torch.tensor([], device=model.device))
        
        # Compute combined loss
        loss_dict = self.multimodal_loss(
            model_outputs=outputs,
            salience_logits=salience_logits,
            all_images_per_sample=all_images_per_sample,
            reference_summaries=reference_summaries,
            decoder_hidden_states=decoder_hidden_states,
            decoder_adapter=decoder_adapter,
            return_diagnostics=True
        )
        
        loss = loss_dict['loss']
        
        # Fix 6: Update EMA for smooth loss monitoring
        # This provides a running average that reduces noise from per-sample variance
        total_loss_val = loss.item() if isinstance(loss, torch.Tensor) else loss
        self._update_loss_ema('total_loss', total_loss_val)
        
        for key in ['loss_ar', 'loss_vardpp', 'loss_global']:
            if key in loss_dict and loss_dict[key] is not None:
                val = loss_dict[key]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                self._update_loss_ema(key, val)
        
        # Add EMA values to loss_dict for callback access
        loss_dict['loss_ar_ema'] = self.loss_ema.get('loss_ar')
        loss_dict['loss_vardpp_ema'] = self.loss_ema.get('loss_vardpp')
        loss_dict['loss_global_ema'] = self.loss_ema.get('loss_global')
        loss_dict['total_loss_ema'] = self.loss_ema.get('total_loss')
        
        # Store loss components in state for callback access
        # This allows LossTrackingCallback to capture and display components
        if not hasattr(self.state, 'last_loss_components'):
            self.state.last_loss_components = {}
        self.state.last_loss_components = loss_dict
        
        # Collect predictions during evaluation if enabled
        if (self.save_predictions and 
            not model.training and 
            salience_logits is not None and 
            all_images_per_sample is not None and
            len(self.collected_predictions) < self.save_predictions_samples):
            self._collect_predictions(
                salience_logits=salience_logits,
                all_images_per_sample=all_images_per_sample,
                all_image_paths_per_sample=all_image_paths_per_sample,
                reference_summaries=reference_summaries,
                loss_dict=loss_dict
            )
        
        # Note: Individual metrics are logged via LossTrackingCallback's formatted output
        # No need to log each component separately to avoid cluttering logs
        
        return (loss, outputs) if return_outputs else loss
    
    def training_step(self, model, inputs, num_items_in_batch=None):
        """
        Override training step to preserve VarDPP-specific inputs.
        
        The parent class pops all inputs, but we need to keep some for loss computation.
        """
        # Store VarDPP-specific data before parent processes inputs
        all_images_per_sample = inputs.get('all_images_per_sample', None)
        reference_summaries = inputs.get('reference_summaries', None)
        
        # Call parent training step (handles forward, backward, optimizer)
        loss = super().training_step(model, inputs, num_items_in_batch)
        
        return loss
    
    def _collect_predictions(
        self, 
        salience_logits: List[torch.Tensor],
        all_images_per_sample: List[List],
        all_image_paths_per_sample: Optional[List[List[str]]],
        reference_summaries: Optional[List[str]],
        loss_dict: Dict[str, Any]
    ):
        """
        Collect image selection predictions during evaluation.
        
        Args:
            salience_logits: Student salience logits for each sample
            all_images_per_sample: Images for each sample (PIL Images)
            all_image_paths_per_sample: Original image paths for each sample
            reference_summaries: Reference summaries for each sample
            loss_dict: Loss components from VarDPP computation
        """
        # Extract teacher probabilities if available (computed during loss)
        teacher_probs_batch = loss_dict.get('teacher_probs', None)
        
        for idx, (logits, images) in enumerate(zip(salience_logits, all_images_per_sample)):
            if len(images) == 0:
                continue  # Skip samples with no images
                
            # Convert logits to probabilities
            student_probs = torch.sigmoid(logits).detach().cpu().tolist()
            
            # Get teacher probabilities for this sample if available
            teacher_probs = None
            if teacher_probs_batch is not None and idx < len(teacher_probs_batch):
                teacher_probs = teacher_probs_batch[idx].detach().cpu().tolist()
            
            # Get image paths for this sample
            image_paths = None
            if all_image_paths_per_sample is not None and idx < len(all_image_paths_per_sample):
                image_paths = all_image_paths_per_sample[idx]
            
            # Create image data with rankings
            image_data = []
            for img_idx, student_prob in enumerate(student_probs):
                # Use provided paths if available, otherwise try to extract from image
                if image_paths is not None and img_idx < len(image_paths):
                    img_path = image_paths[img_idx]
                elif img_idx < len(images):
                    img = images[img_idx]
                    if hasattr(img, 'filename'):
                        img_path = img.filename
                    elif isinstance(img, str):
                        img_path = img
                    else:
                        img_path = f"image_{idx}_{img_idx}"
                else:
                    img_path = f"image_{idx}_{img_idx}"
                
                img_info = {
                    "path": str(img_path),  # Ensure it's a string
                    "student_prob": round(student_prob, 4),
                    "rank": None,  # Will be set after sorting
                    "selected": None  # Will be set based on top-k
                }
                
                # Add teacher probability if available
                if teacher_probs is not None and img_idx < len(teacher_probs):
                    img_info["teacher_prob"] = round(teacher_probs[img_idx], 4)
                
                image_data.append(img_info)
            
            # Sort by student probability (descending) and assign ranks
            image_data.sort(key=lambda x: x['student_prob'], reverse=True)
            for rank, img_info in enumerate(image_data, start=1):
                img_info['rank'] = rank
                # Mark top mu images as selected
                target_mu = self.vardpp_config.get('mu', 2.0)
                img_info['selected'] = (rank <= int(target_mu + 0.5))
            
            # Extract top-k selected image paths
            top_k_selected = [
                img['path'] for img in image_data 
                if img['selected']
            ]
            
            # Create sample record
            sample_record = {
                "sample_id": len(self.collected_predictions),
                "reference_summary": reference_summaries[idx] if reference_summaries else None,
                "num_images": len(images),
                "target_mu": self.vardpp_config.get('mu', 2.0),
                "images": image_data,
                "top_k_selected": top_k_selected
            }
            
            self.collected_predictions.append(sample_record)
            
            # Stop if we've collected enough samples
            if len(self.collected_predictions) >= self.save_predictions_samples:
                break
    
    def _save_predictions_to_json(self, output_dir: str, eval_step: int, epoch: float):
        """
        Save collected predictions to JSON file.
        
        Args:
            output_dir: Directory to save predictions
            eval_step: Current evaluation step
            epoch: Current epoch
        """
        if len(self.collected_predictions) == 0:
            return
        
        # Create predictions directory
        predictions_dir = Path(output_dir) / "image_predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # Create output file with step and epoch info
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"predictions_step{eval_step}_epoch{epoch:.2f}_{timestamp}.json"
        output_path = predictions_dir / filename
        
        # Create output data structure
        output_data = {
            "metadata": {
                "eval_step": eval_step,
                "epoch": round(epoch, 4),
                "timestamp": timestamp,
                "num_samples": len(self.collected_predictions),
                "vardpp_config": {
                    "mu": self.vardpp_config.get('mu', 2.0),
                    "gamma": self.vardpp_config.get('gamma', 1.5),
                    "sigma": self.vardpp_config.get('sigma', 0.8),
                    "siglip_model": self.vardpp_config.get('siglip_model', 'google/siglip-so400m-patch14-384')
                }
            },
            "samples": self.collected_predictions
        }
        
        # Save to JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Saved {len(self.collected_predictions)} prediction samples to: {output_path}")
        
        # Clear collected predictions for next evaluation
        self.collected_predictions = []
    
    def evaluate(self, *args, **kwargs):
        """
        Override evaluate to save predictions after evaluation completes.
        """
        # Clear any previous predictions
        self.collected_predictions = []
        
        # Run evaluation
        output = super().evaluate(*args, **kwargs)
        
        # Save predictions if any were collected
        if self.save_predictions and len(self.collected_predictions) > 0:
            self._save_predictions_to_json(
                output_dir=self.args.output_dir,
                eval_step=self.state.global_step,
                epoch=self.state.epoch if self.state.epoch is not None else 0.0
            )
        
        return output

