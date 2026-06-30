import torch
import gc
import logging
from transformers import Trainer
from transformers.trainer_callback import TrainerCallback

from .gradient_logging import GradientStatsLogger


class MemoryCleanupCallback(TrainerCallback):
    """Callback to perform memory cleanup during training."""
    
    def __init__(self, cleanup_every_n_steps=5):
        self.cleanup_every_n_steps = cleanup_every_n_steps
    
    def on_step_end(self, args, state, control, **kwargs):
        """Clean up memory every N steps."""
        if state.global_step % self.cleanup_every_n_steps == 0:
            gc.collect()
            torch.cuda.empty_cache()
    
    def on_epoch_end(self, args, state, control, **kwargs):
        """Clean up memory at the end of each epoch."""
        gc.collect()
        torch.cuda.empty_cache()
    
    def on_evaluate(self, args, state, control, **kwargs):
        """Clean up memory before evaluation."""
        gc.collect()
        torch.cuda.empty_cache()

class MemoryEfficientTrainer(Trainer):
    """Trainer with enhanced memory management, gradient logging, and Adafactor support"""

    def __init__(self, *args, adafactor_config=None, **kwargs):
        self.adafactor_config = adafactor_config or {}
        self.gradient_logger = kwargs.pop("gradient_logger", None)
        super().__init__(*args, **kwargs)
        # Add memory cleanup callback
        self.add_callback(MemoryCleanupCallback(cleanup_every_n_steps=5))
    
    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """Override to properly handle Adafactor with AdafactorSchedule."""
        if self.args.optim == "adafactor" and self.adafactor_config.get('adafactor_relative_step', True):
            # Use the official Adafactor + AdafactorSchedule combination
            from transformers.optimization import Adafactor, AdafactorSchedule
            
            # Create Adafactor optimizer with your exact settings
            adafactor_kwargs = {
                'scale_parameter': self.adafactor_config.get('adafactor_scale_parameter', True),
                'relative_step': self.adafactor_config.get('adafactor_relative_step', True),
                'warmup_init': self.adafactor_config.get('adafactor_warmup_init', True),
                'clip_threshold': self.adafactor_config.get('adafactor_clip_threshold', 1.0),
                'weight_decay': self.args.weight_decay,
                'lr': None,  # Must be None when using relative_step=True
            }
            
            # Filter parameters that require gradients
            optimizer_grouped_parameters = [
                {"params": [p for p in self.model.parameters() if p.requires_grad]}
            ]
            
            self.optimizer = Adafactor(
                optimizer_grouped_parameters,
                **adafactor_kwargs
            )
            
            # Create AdafactorSchedule as the official way to handle Adafactor scheduling
            self.lr_scheduler = AdafactorSchedule(self.optimizer)
            
            print(f"Created Adafactor optimizer with settings: {adafactor_kwargs}")
            print("Created AdafactorSchedule for proper Adafactor learning rate management")
            
        else:
            # Use default optimizer and scheduler creation for other cases
            super().create_optimizer_and_scheduler(num_training_steps)
    
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Override training step to add memory cleanup."""
        
        # Call parent training step (includes forward, loss computation, and backward)
        loss = super().training_step(model, inputs, num_items_in_batch)

        if self.gradient_logger is not None:
            backward_pass = getattr(self.state, "global_step", None)
            if backward_pass is None:
                backward_pass = getattr(self.state, "step", 0)
            self.gradient_logger.log(
                model=model,
                trainer_state=self.state,
                loss=loss,
                backward_pass=backward_pass,
            )
        
        # Clean up memory after every training step for very tight memory situations
        if self.state.global_step % 2 == 0:  # Every 2 steps
            gc.collect()
        
        return loss
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Override prediction step to add memory cleanup."""
        # Call parent prediction step
        result = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        
        # Clean up after prediction
        gc.collect()
        
        return result
