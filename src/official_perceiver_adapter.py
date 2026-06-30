"""
Adapter for official flamingo_pytorch PerceiverResampler to work with our LLaVA-OneVision model.
This replaces our custom StablePerceiverResampler with the proven official implementation.
"""

import torch
import torch.nn as nn
from einops import rearrange, repeat
from flamingo_pytorch import PerceiverResampler


class OfficialPerceiverAdapter(nn.Module):
    """
    Adapter that wraps the official PerceiverResampler to match our interface.
    
    Input: 3D tensor [batch, seq, dim] 
    Output: 4D tensor [batch, time=1, num_latents, dim]
    """
    
    def __init__(
        self,
        dim: int = 3584,
        depth: int = 6,
        dim_head: int = 128,
        heads: int = 28,
        num_latents: int = 64,
        num_media_embeds: int = 5,
        ff_mult: int = 4,
        debug: bool = False
    ):
        super().__init__()
        self.debug = debug
        self.num_latents = num_latents
        
        # Create official PerceiverResampler
        self.perceiver = PerceiverResampler(
            dim=dim,
            depth=depth,
            dim_head=dim_head,
            heads=heads,
            num_latents=num_latents,
            num_media_embeds=num_media_embeds,
            ff_mult=ff_mult
        )

        self._reinitialize_perceiver_parameters()
    
    def _reinitialize_perceiver_parameters(self) -> None:
        with torch.no_grad():
            self.perceiver.latents.normal_(mean=0.0, std=1e-3)
            self.perceiver.media_pos_emb.zero_()

            self.perceiver.norm.weight.fill_(1.0)
            self.perceiver.norm.bias.zero_()

            for layer_idx, (attn, ff) in enumerate(self.perceiver.layers):
                attn.norm_media.weight.fill_(1.0)
                attn.norm_media.bias.zero_()
                attn.norm_latents.weight.fill_(1.0)
                attn.norm_latents.bias.zero_()

                nn.init.xavier_uniform_(attn.to_q.weight, gain=0.02)
                nn.init.xavier_uniform_(attn.to_kv.weight, gain=0.02)
                nn.init.xavier_uniform_(attn.to_out.weight, gain=0.02)

                if attn.to_q.bias is not None:
                    attn.to_q.bias.zero_()
                if attn.to_kv.bias is not None:
                    attn.to_kv.bias.zero_()
                if attn.to_out.bias is not None:
                    attn.to_out.bias.zero_()

                ff_ln = ff[0]
                ff_first = ff[1]
                ff_second = ff[3]

                ff_ln.weight.fill_(1.0)
                ff_ln.bias.zero_()

                nn.init.xavier_uniform_(ff_first.weight, gain=0.02)
                if ff_first.bias is not None:
                    ff_first.bias.zero_()

                nn.init.xavier_uniform_(ff_second.weight, gain=0.02)
                if ff_second.bias is not None:
                    ff_second.bias.zero_()

    def reset_parameters(self) -> None:
        self._reinitialize_perceiver_parameters()

    def set_dtype_and_device(self, dtype: torch.dtype, device: torch.device):
        """
        Set the dtype and device for the perceiver. This should be called after model loading
        to ensure consistency with the model's precision (e.g., bf16 for mixed precision training).
        Handles both regular tensors and meta tensors (used during model initialization).
        """
        if self.debug:
            print(f"[DEBUG] Setting perceiver dtype to {dtype} and device to {device}")
            print(f"[DEBUG] Current perceiver device: {self.perceiver.latents.device}")
        
        # Check if the perceiver is on meta device (happens during from_pretrained)
        if self.perceiver.latents.device.type == 'meta':
            if self.debug:
                print(f"[DEBUG] Perceiver on meta device, using to_empty() for materialization")
            # Use to_empty() to materialize meta tensors without data copying
            self.perceiver = self.perceiver.to_empty(device=device)
            # Then convert dtype if needed
            if self.perceiver.latents.dtype != dtype:
                self.perceiver = self.perceiver.to(dtype=dtype)
            
            # CRITICAL FIX: Reinitialize parameters after materialization
            # to_empty() allocates memory but does NOT initialize values, leaving garbage data!
            # This was causing NaN issues when uninitialized media_pos_emb was added to inputs
            self._reinitialize_perceiver_parameters()
        else:
            # Regular case: perceiver already materialized
            self.perceiver = self.perceiver.to(dtype=dtype, device=device)
    
    def _log_tensor_stats(self, name: str, tensor: torch.Tensor) -> None:
        if not self.debug or tensor is None:
            return

        with torch.no_grad():
            nan_mask = torch.isnan(tensor)
            inf_mask = torch.isinf(tensor)
            nan_count = nan_mask.sum().item()
            inf_count = inf_mask.sum().item()

            finite_mask = ~(nan_mask | inf_mask)
            finite_values = tensor[finite_mask]

            if finite_values.numel() > 0:
                finite_stats = finite_values.detach().float()
                mean_val = finite_stats.mean().item()
                std_val = finite_stats.std(unbiased=False).item()
                min_val = finite_stats.min().item()
                max_val = finite_stats.max().item()
                print(
                    f"[DEBUG] {name}: mean={mean_val:.6f}, std={std_val:.6f}, min={min_val:.6f}, max={max_val:.6f}, nan={nan_count}, inf={inf_count}"
                )
            else:
                print(f"[DEBUG] {name}: all values are non-finite (nan={nan_count}, inf={inf_count})")

    def _run_perceiver_with_diagnostics(self, x: torch.Tensor) -> torch.Tensor:
        perceiver = self.perceiver

        if x.ndim == 3:
            x = rearrange(x, 'b n d -> b 1 n d')

        times = x.shape[1]
        media_pos_emb = perceiver.media_pos_emb[:times].to(dtype=x.dtype, device=x.device)
        x = x + media_pos_emb
        self._log_tensor_stats("perceiver.input_with_pos", x)

        latents = repeat(
            perceiver.latents.to(dtype=x.dtype, device=x.device),
            'n d -> b m n d',
            b=x.shape[0],
            m=times
        )
        self._log_tensor_stats("perceiver.latents_initial", latents)

        for layer_idx, (attn, ff) in enumerate(perceiver.layers):
            attn_out = attn(x, latents)
            self._log_tensor_stats(f"perceiver.layer_{layer_idx}.attn_out", attn_out)

            latents = attn_out + latents
            self._log_tensor_stats(f"perceiver.layer_{layer_idx}.latents_after_attn", latents)

            ff_out = ff(latents)
            self._log_tensor_stats(f"perceiver.layer_{layer_idx}.ff_out", ff_out)

            latents = ff_out + latents
            self._log_tensor_stats(f"perceiver.layer_{layer_idx}.latents_after_ff", latents)

        latents = perceiver.norm(latents)
        self._log_tensor_stats("perceiver.norm_out", latents)

        return latents

    def _forward_with_autocast(self, x: torch.Tensor, autocast_ctx, autocast_args, autocast_kwargs):
        autocast_dtype = autocast_kwargs.get("dtype", x.dtype)
        x_autocast = x.to(autocast_dtype) if x.dtype != autocast_dtype else x
        with autocast_ctx(*autocast_args, **autocast_kwargs):
            output = self._run_perceiver_with_diagnostics(x_autocast)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that adapts our interface to the official implementation.
        
        Args:
            x: Input tensor of shape [batch, seq, dim] (3D)
            
        Returns:
            Output tensor of shape [batch, time=1, num_latents, dim] (4D)
        """
        # Minimal debug output
        if self.debug:
            print(f"[DEBUG] PerceiverAdapter: input {x.shape}, dtype {x.dtype}")
        
        # Store original dtype to preserve it
        original_dtype = x.dtype
        
        # Check for NaN/Inf in input
        if torch.isnan(x).any() or torch.isinf(x).any():
            nan_count = torch.isnan(x).sum().item()
            inf_count = torch.isinf(x).sum().item()
            print(f"[ERROR] NaN/Inf in INPUT: nan={nan_count}, inf={inf_count}")
            # Return zeros instead of propagating NaN/Inf
            batch_size = x.shape[0]
            return torch.zeros(batch_size, 1, self.num_latents, x.shape[-1], 
                             dtype=original_dtype, device=x.device)
        
        # Forward through official PerceiverResampler
        try:
            if self.perceiver.latents.device != x.device:
                self.perceiver = self.perceiver.to(device=x.device)

            input_dtype = x.dtype
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            autocast_ctx = None
            autocast_args = ()
            autocast_kwargs = {"dtype": autocast_dtype}

            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                autocast_ctx = torch.amp.autocast
                autocast_args = ("cuda",)
            else:
                autocast_ctx = torch.cuda.amp.autocast

            output = self._forward_with_autocast(x, autocast_ctx, autocast_args, autocast_kwargs)

            if output.dtype != input_dtype:
                output = output.to(input_dtype)

            # Check for NaN/Inf in output (always enabled for safety)
            if torch.isnan(output).any() or torch.isinf(output).any():
                nan_count = torch.isnan(output).sum().item()
                inf_count = torch.isinf(output).sum().item()
                print(f"[ERROR] Perceiver NaN/Inf detected: nan={nan_count}, inf={inf_count}")
            
            return output
            
        except Exception as e:
            print(f"[ERROR] Official PerceiverResampler failed: {e}")
            print(f"[ERROR] Input shape was: {x.shape}")
            print(f"[ERROR] Input dtype was: {x.dtype}")
            import traceback
            traceback.print_exc()
            
            # Return zeros as fallback
            batch_size = x.shape[0]
            time_dim = x.shape[1]
            return torch.zeros(batch_size, time_dim, self.num_latents, x.shape[-1], 
                             dtype=original_dtype, device=x.device)


# For backward compatibility, create an alias
StablePerceiverResampler = OfficialPerceiverAdapter