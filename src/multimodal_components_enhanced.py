"""
Enhanced multimodal components for LLaVA-OneVision with 28-layer DVP
Includes deep visual processing to match LLM feature depth at gated attention layers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Optional, Tuple, Dict, List, Union
from flamingo_pytorch import GatedCrossAttentionBlock
from src.official_perceiver_adapter import OfficialPerceiverAdapter


class GradientScaler(Function):
    """
    Custom autograd function that scales gradients during backward pass.
    This helps prevent vanishing gradients in deep networks like the DVP.
    
    Forward: identity function (pass through unchanged)
    Backward: multiply gradient by scale factor
    """
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


def scale_gradients(x: torch.Tensor, scale: float) -> torch.Tensor:
    """
    Apply gradient scaling to a tensor. During forward pass, this is identity.
    During backward pass, gradients are multiplied by the scale factor.
    
    Args:
        x: Input tensor
        scale: Factor to multiply gradients by during backward pass
    
    Returns:
        Same tensor (forward pass is identity)
    """
    if scale == 1.0:
        return x
    return GradientScaler.apply(x, scale)


class RMSNorm(nn.Module):
    """RMSNorm implementation matching Qwen2 with enhanced numerical stability"""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        # Enhanced epsilon for better numerical stability, especially in deep networks
        self.variance_epsilon = max(eps, 1e-4)  # Increased from 1e-5 to 1e-4 for better stability

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class FlashAttentionSelfAttention(nn.Module):
    """Flash Attention implementation for DVP"""
    
    def __init__(self, hidden_size, num_heads, use_flash_attention=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_flash_attention = use_flash_attention
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # Combined q, k, v projection for efficiency
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
    
    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        original_dtype = hidden_states.dtype
        
        # Project to q, k, v
        qkv = self.qkv_proj(hidden_states)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(0, 1, 3, 2, 4)  # (batch, seq_len, num_heads, 3, head_dim)
        q, k, v = qkv.unbind(dim=3)  # Each: (batch, seq_len, num_heads, head_dim)
        
        if not self.use_flash_attention:
            attn_output = self._standard_attention(q, k, v, attention_mask)
        else:
            try:
                # Use Flash Attention
                from flash_attn import flash_attn_func
                
                # Reshape for flash attention: (batch_size, seq_len, num_heads, head_dim)
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
                
                # Flash attention requires fp16/bf16 - convert if needed
                flash_dtype = None
                if original_dtype == torch.float32:
                    if torch.cuda.is_bf16_supported():
                        flash_dtype = torch.bfloat16
                    else:
                        flash_dtype = torch.float16
                    q = q.to(flash_dtype)
                    k = k.to(flash_dtype)
                    v = v.to(flash_dtype)
                elif original_dtype not in [torch.float16, torch.bfloat16]:
                    attn_output = self._standard_attention(q, k, v, attention_mask)

                if self.use_flash_attention:
                    attn_output = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
                    if flash_dtype is not None:
                        attn_output = attn_output.to(original_dtype)
                    attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
            except (ImportError, RuntimeError) as e:
                # Allow fallback to standard attention for Flash Attention issues only
                if "Flash" in str(e) or "ImportError" in str(type(e).__name__) or "flash_attn" in str(e).lower():
                    # Flash Attention specific error or import error - fallback to standard attention
                    attn_output = self._standard_attention(q, k, v, attention_mask)
                else:
                    # Re-raise other RuntimeErrors (no fallback for non-Flash issues)
                    raise e
        
        # Output projection
        output = self.out_proj(attn_output.to(original_dtype))
        return output
    
    def _standard_attention(self, q, k, v, attention_mask=None):
        """Fallback standard attention implementation"""
        # q, k, v come in as (batch, seq_len, num_heads, head_dim)
        if q.dim() != 4:
            raise ValueError(f"Unexpected tensor rank for attention: {q.dim()}")

        batch_size, seq_len = q.shape[0], q.shape[1]

        # Transpose to (batch, num_heads, seq_len, head_dim) for standard attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Compute attention scores
        scale = 1.0 / (self.head_dim ** 0.5)

        with torch.autocast(device_type="cuda", dtype=torch.float32):
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attention_mask is not None:
                attn_scores = attn_scores + attention_mask
            attn_probs = attn_scores.softmax(dim=-1)

        attn_output = torch.matmul(attn_probs.to(v.dtype), v)
        
        # Reshape back to (batch_size, seq_len, hidden_size)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        
        return attn_output


class DVPBlock(nn.Module):
    """Single transformer block for visual feature processing matching LLM architecture"""
    
    def __init__(self, hidden_size=3584, num_heads=28, intermediate_size=18944, rms_norm_eps=1e-6, use_flash_attention=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.intermediate_size = intermediate_size
        
        # Pre-LN RMSNorm layers (matching Qwen2 architecture)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        
        # Use FlashAttentionSelfAttention module (with fallback to standard attention if Flash Attention fails)
        use_flash = True if use_flash_attention is None else use_flash_attention
        self.self_attn = FlashAttentionSelfAttention(hidden_size, num_heads, use_flash_attention=use_flash)
        
        # Feed-forward network with SwiGLU activation (matching Qwen2)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        # Initialize weights similar to LLM
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following Qwen2 initialization scheme with numerical stability"""
        # Flash Attention layer handles its own initialization
        # No specific initialization needed for the custom attention module here
        
        # Xavier uniform for feed-forward weights with extra small std for fp16 stability
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.up_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.down_proj.weight, gain=0.5)
        
        # Initialize biases to zero if they exist
        if hasattr(self.self_attn, 'in_proj_bias') and self.self_attn.in_proj_bias is not None:
            nn.init.zeros_(self.self_attn.in_proj_bias)
        if hasattr(self.self_attn, 'out_proj') and self.self_attn.out_proj.bias is not None:
            nn.init.zeros_(self.self_attn.out_proj.bias)
    
    def swiglu(self, gate, up):
        """
        SwiGLU activation function used in Qwen2
        Fixed implementation that avoids large tensor concatenation
        
        Args:
            gate: Gate projection output [batch, seq, intermediate_size]
            up: Up projection output [batch, seq, intermediate_size]
        Returns:
            SwiGLU activated features [batch, seq, intermediate_size]
        """
        return F.silu(gate) * up
    
    def forward(self, hidden_states, attention_mask=None):
        # Use input dtype for mixed precision support
        original_dtype = hidden_states.dtype
        
        # Pre-LN architecture: normalize before attention
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        # Self-attention
        attn_output = self.self_attn(hidden_states, attention_mask=attention_mask)

        # Residual connection
        hidden_states = residual + attn_output
        
        # Pre-LN architecture: normalize before feed-forward
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        
        # Feed-forward with SwiGLU - FIXED: avoid large tensor concatenation
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)

        # Numerical guard: clamp projections to prevent overflow in SwiGLU
        clamp_limit = 30.0 if hidden_states.dtype == torch.float32 else 20.0
        gate = torch.clamp(gate, min=-clamp_limit, max=clamp_limit)
        up = torch.clamp(up, min=-clamp_limit, max=clamp_limit)

        hidden_states = self.swiglu(gate, up)
        hidden_states = self.down_proj(hidden_states)

        # Residual connection
        hidden_states = residual + hidden_states
        
        # Ensure output matches input dtype
        return hidden_states.to(original_dtype)


class _CachedActivation(Function):
    """Detach cached activations while preserving gradient flow back to inputs."""

    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        # Return a detached tensor for safe caching across gradient checkpointing
        return input.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:
        # Pass gradients straight back to the original input
        return grad_output


class DVPStack(nn.Module):
    """28-layer DVP matching LLM processing depth"""
    
    def __init__(self, hidden_size=3584, num_heads=28, intermediate_size=18944, num_layers=28, rms_norm_eps=1e-6, use_flash_attention=None, gated_attention_layers=None, debug: bool = False, verbose_init: bool = False, gradient_scale_factor: float = 1.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.debug = debug
        self._verbose_init = verbose_init
        
        # Gradient scaling: scale up gradients for deeper layers to prevent vanishing
        # Scale increases linearly from 1.0 at layer 1 to gradient_scale_factor at final layer
        self.gradient_scale_factor = gradient_scale_factor
        
        # Use provided gated_attention_layers from config, or fallback to default
        self.gated_attention_layers = gated_attention_layers if gated_attention_layers is not None else [4, 8, 12, 16, 20, 24]
        
        # Auto-detect Flash Attention if not specified - allow fallback to standard attention
        if use_flash_attention is None:
            try:
                from src.utils import detect_flash_attention_support
                flash_support = detect_flash_attention_support()
                use_flash_attention = (flash_support == "flash_attention_2")
                if self._verbose_init:
                    if use_flash_attention:
                        print(f"🔥 DVP using Flash Attention for {num_layers} layers")
                    else:
                        print(f"📎 DVP using standard attention for {num_layers} layers")
            except ImportError:
                # Fallback: try to detect Flash Attention directly
                try:
                    import flash_attn
                    use_flash_attention = torch.cuda.is_available()
                    if self._verbose_init:
                        print(f"🔥 DVP using Flash Attention (direct detection) for {num_layers} layers")
                except ImportError:
                    use_flash_attention = False
                    if self._verbose_init:
                        print(f"📎 DVP using standard attention (Flash Attention not available) for {num_layers} layers")
        
        self.use_flash_attention = use_flash_attention
        
        # Stack of transformer blocks with Flash Attention support
        self.layers = nn.ModuleList([
            DVPBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                intermediate_size=intermediate_size,
                rms_norm_eps=rms_norm_eps,
                use_flash_attention=use_flash_attention
            ) for _ in range(num_layers)
        ])

        # Final layer norm (matching Qwen2) with enhanced epsilon
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        
        # Cache for layer outputs (gated_attention_layers already set in __init__)
        self.layer_outputs = {}
        self._activation_alert_printed = False
    
    def forward(self, hidden_states, attention_mask=None, return_gated_layers=True, use_gradient_checkpointing=False):
        """
        Forward pass through 28-layer DVP
        
        Args:
            hidden_states: [B, seq_len, hidden_size]
            attention_mask: Optional attention mask
            return_gated_layers: Whether to return intermediate layers for gated attention
            use_gradient_checkpointing: Whether to use gradient checkpointing (disabled by default to avoid double backward issues)
            
        Returns:
            final_hidden_states: [B, seq_len, hidden_size]
            gated_layer_outputs: Dict of layer outputs for gated attention (if requested)
        """
        # Preserve original dtype for mixed precision support
        original_dtype = hidden_states.dtype

        # NUMERICAL STABILITY: Check input for NaN/Inf values - DO NOT SILENTLY FIX
        if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
            print(f"[CRITICAL ERROR] NaN/Inf detected in DVP input!")
            print(f"[CRITICAL ERROR] Input shape: {hidden_states.shape}")
            nan_count = torch.isnan(hidden_states).sum()
            inf_count = torch.isinf(hidden_states).sum()
            print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
            print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")
            print(f"[CRITICAL ERROR] This indicates the problem is BEFORE the DVP!")
            print(f"[CRITICAL ERROR] Check perceiver resampler, multimodal projector, or temperature scaling.")
            # Print finite value statistics for debugging
            finite_mask = torch.isfinite(hidden_states)
            if finite_mask.any():
                finite_values = hidden_states[finite_mask]
                print(f"[DEBUG] Finite values - min: {finite_values.min():.6f}, max: {finite_values.max():.6f}")
                print(f"[DEBUG] Finite values - mean: {finite_values.mean():.6f}, std: {finite_values.std():.6f}")
            
            # Do NOT silently fix - let the error propagate so we can trace the source
            raise ValueError("NaN/Inf detected in DVP input. Check upstream components.")

        self.layer_outputs = {}
        self._activation_alert_printed = False
        
        for i, layer in enumerate(self.layers):
            # Enhanced debugging: Check state before each layer
            if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
                print(f"[ERROR] NaN/Inf in DVP BEFORE layer {i + 1}")
                print(f"[ERROR] Shape: {hidden_states.shape}")
                nan_count = torch.isnan(hidden_states).sum()
                inf_count = torch.isinf(hidden_states).sum()
                print(f"[ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
                print(f"[ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")
                break

            # Log input stats before processing (debug only)
            if self.debug:
                with torch.no_grad():
                    input_stats = hidden_states.float()
                    print(f"[DEBUG] DVP layer {i + 1} input: mean={input_stats.mean().item() if input_stats.mean().device.type != 'meta' else input_stats.mean():.6f}, "
                          f"std={input_stats.std().item() if input_stats.std().device.type != 'meta' else input_stats.std():.6f}, "
                          f"min={input_stats.min().item() if input_stats.min().device.type != 'meta' else input_stats.min():.6f}, "
                          f"max={input_stats.max().item() if input_stats.max().device.type != 'meta' else input_stats.max():.6f}")

            if use_gradient_checkpointing and hidden_states.requires_grad:
                # Use gradient checkpointing only if explicitly requested
                # This is disabled by default to prevent "backward through graph a second time" errors
                hidden_states = torch.utils.checkpoint.checkpoint(
                    layer, hidden_states, attention_mask, use_reentrant=False
                )
                continue

            # Enhanced debugging: Step through layer components individually
            # Add detailed debugging for ALL layers to catch where the issue starts
            if self.debug:
                print(f"[DEBUG] Layer {i + 1}: Processing attention...")
            # Pre-norm for attention
            attn_input = layer.input_layernorm(hidden_states)

            # Check attention input
            if torch.isnan(attn_input).any() or torch.isinf(attn_input).any():
                print(f"[ERROR] NaN/Inf in attention INPUT for layer {i + 1}")
                break

            # Attention computation
            attn_output = layer.self_attn(attn_input, attention_mask)

            # Check attention output
            if torch.isnan(attn_output).any() or torch.isinf(attn_output).any():
                print(f"[ERROR] NaN/Inf in attention OUTPUT for layer {i + 1}")
                break

            # Attention residual
            hidden_states = hidden_states + attn_output

            # Check after attention residual
            if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
                print(f"[ERROR] NaN/Inf AFTER attention residual for layer {i + 1}")
                break

            if self.debug:
                print(f"[DEBUG] Layer {i + 1}: Processing feedforward...")
            # Pre-norm for feedforward
            ff_input = layer.post_attention_layernorm(hidden_states)

            # Check feedforward input
            if torch.isnan(ff_input).any() or torch.isinf(ff_input).any():
                print(f"[ERROR] NaN/Inf in feedforward INPUT for layer {i + 1}")
                break

            # Feedforward computation
            gate = layer.gate_proj(ff_input)
            up = layer.up_proj(ff_input)
            activated = F.silu(gate) * up
            ff_output = layer.down_proj(activated)

            # Check feedforward output
            if torch.isnan(ff_output).any() or torch.isinf(ff_output).any():
                print(f"[ERROR] NaN/Inf in feedforward OUTPUT for layer {i + 1}")
                break

            # Feedforward residual
            hidden_states = hidden_states + ff_output
            
            # Apply gradient scaling to help gradients flow through deep layers
            # Scale increases linearly with depth: layer 1 -> scale=1.0, layer N -> scale=gradient_scale_factor
            if self.gradient_scale_factor > 1.0 and self.training:
                layer_scale = 1.0 + (self.gradient_scale_factor - 1.0) * (i / (self.num_layers - 1))
                hidden_states = scale_gradients(hidden_states, layer_scale)

            # Final check after layer processing
            if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
                print(f"[ERROR] NaN/Inf AFTER complete layer {i + 1} processing")
                break

            # Continuous monitoring: Log output stats after processing (debug only)
            if self.debug:
                with torch.no_grad():
                    output_stats = hidden_states.float()
                    print(f"[DEBUG] DVP layer {i + 1} output: mean={output_stats.mean().item() if output_stats.mean().device.type != 'meta' else output_stats.mean():.6f}, "
                          f"std={output_stats.std().item() if output_stats.std().device.type != 'meta' else output_stats.std():.6f}, "
                          f"min={output_stats.min().item() if output_stats.min().device.type != 'meta' else output_stats.min():.6f}, "
                          f"max={output_stats.max().item() if output_stats.max().device.type != 'meta' else output_stats.max():.6f}")

                    # Additional monitoring for layers 10+ where issues occur
                    if i + 1 >= 10:
                        print(f"[DEBUG] Layer {i + 1} final: shape={hidden_states.shape}, dtype={hidden_states.dtype}")

            self._log_activation_stats(f"dvp.layer_{i + 1}", hidden_states)
            
            # Store outputs for gated attention layers (1-indexed to match LLM)
            if return_gated_layers and (i + 1) in self.gated_attention_layers:
                cached_activation = hidden_states.to(original_dtype)
                self.layer_outputs[i + 1] = cached_activation
        
        # Final normalization
        hidden_states = self.norm(hidden_states)

        self._log_activation_stats("dvp.final_norm", hidden_states)
        
        # Ensure output matches input dtype
        hidden_states = hidden_states.to(original_dtype)
        
        if return_gated_layers:
            return hidden_states, self.layer_outputs
        else:
            return hidden_states

    def _log_activation_stats(self, name: str, tensor: torch.Tensor) -> None:
        if tensor is None or not isinstance(tensor, torch.Tensor):
            return

        with torch.no_grad():
            data = tensor.detach()
            if data.is_sparse:
                data = data.coalesce().to_dense()
            data = data.float()

            total_elements = data.numel()
            if total_elements == 0:
                return

            finite_mask = torch.isfinite(data)
            finite_count = finite_mask.sum()
            nan_count = torch.isnan(data).sum()
            inf_count = torch.isinf(data).sum()
            
            # Convert to Python values if not on meta device
            if finite_count.device.type != 'meta':
                finite_count_val = finite_count.item()
                nan_count_val = nan_count.item()
                inf_count_val = inf_count.item()
            else:
                finite_count_val = finite_count
                nan_count_val = nan_count
                inf_count_val = inf_count

            if nan_count_val > 0 or inf_count_val > 0:
                if not self._activation_alert_printed:
                    print(
                        f"[ActivationCheck] Non-finite activations in {name}: "
                        f"nan={nan_count_val}, inf={inf_count_val}, total={total_elements}"
                    )
                    if finite_count_val > 0:
                        finite_values = data[finite_mask]
                        if finite_values.device.type != 'meta':
                            mean_val = finite_values.mean().item()
                            std_val = finite_values.std(unbiased=False).item()
                            min_val = finite_values.min().item()
                            max_val = finite_values.max().item()
                        else:
                            mean_val = finite_values.mean()
                            std_val = finite_values.std(unbiased=False)
                            min_val = finite_values.min()
                            max_val = finite_values.max()
                        print(
                            f"[ActivationCheck] {name} finite stats: mean={mean_val:.6f}, "
                            f"std={std_val:.6f}, min={min_val:.6f}, max={max_val:.6f}"
                        )
                    self._activation_alert_printed = True


class MultiImageProcessor(nn.Module):
    """
    Enhanced processor with 28-layer DVP for deep visual feature processing
    Matches LLM processing depth at gated attention injection points
    """
    
    def __init__(
        self,
        dim: int = 3584,  # LLaVA OneVision dimension  
        num_latents: int = 64,  # Fixed output size from perceiver
        max_images: int = 20,  # Maximum images per instance
        patches_per_image: int = 729,  # SigLIP patches per image (27x27); updated dynamically when needed
        perceiver_depth: int = 8,  # Initial perceiver processing depth
        attention_heads: int = 28,  # Qwen2 has 28, we're using reduced due to memory contraints.
        ff_mult: int = 4,
        dvp_layers: int = 28,  # Deep visual processing layers
        rms_norm_eps: float = 1e-6,
        use_dvp: bool = True,  # New flag for architectural choice
        debug: bool = False,  # Enable debug output
        target_dtype: torch.dtype = None,  # Target dtype for perceiver initialization
        gated_attention_layers: list = None  # Which DVP layers to output for LLM gating
    ):
        super().__init__()
        
        self.dim = dim
        self.num_latents = num_latents
        self.max_images = max_images
        self.patches_per_image = patches_per_image
        self.use_dvp = use_dvp
        self.debug = debug
        self.target_dtype = target_dtype if target_dtype is not None else torch.float32
        
        # Stage 1: Perceiver resampler for initial processing (always present)
        # Use reasonable limit for perceiver (much smaller than max_images for efficiency)
        perceiver_max_images = min(max_images, 10)  # Cap at 10 for perceiver efficiency
        self.perceiver_resampler = OfficialPerceiverAdapter(
            dim=dim,
            depth=perceiver_depth,
            dim_head=dim // attention_heads,  # 3584/28 = 128
            heads=attention_heads,
            num_latents=num_latents,
            num_media_embeds=perceiver_max_images,  # Use reasonable limit
            ff_mult=ff_mult,
            debug=debug  # Enable debug to monitor official PerceiverResampler
        )
        
        # CRITICAL FIX: Initialize perceiver with correct dtype from the start
        # Only set dtype if not on meta device (meta device is used during from_pretrained initialization)
        if self.target_dtype != torch.float32 and self.perceiver_resampler.perceiver.latents.device.type != 'meta':
            print(f"[INFO] 🎯 Initializing perceiver with target dtype: {self.target_dtype}")
            self.perceiver_resampler.set_dtype_and_device(self.target_dtype, torch.device('cpu'))
            print(f"[INFO] ✅ Perceiver initialized with dtype: {self.perceiver_resampler.perceiver.latents.dtype}")
        elif self.perceiver_resampler.perceiver.latents.device.type == 'meta':
            print(f"[INFO] ⏳ Perceiver on meta device, will materialize after model loading")
        
        # Stage 2: DVP for deep processing (configurable)
        if self.use_dvp:
            # Enhanced epsilon for better numerical stability in deep networks
            enhanced_rms_norm_eps = max(rms_norm_eps, 1e-4)  # Minimum 1e-4 for stability
            # Pass gated_attention_layers from config to DVP
            # This ensures DVP only computes outputs for layers that will actually be used
            self.dvp = DVPStack(
                hidden_size=dim,
                num_heads=attention_heads,
                intermediate_size=dim * max(ff_mult, 1),  # Ensure valid intermediate size
                num_layers=dvp_layers,
                rms_norm_eps=enhanced_rms_norm_eps,
                use_flash_attention=False,  # Force standard attention for stability
                gated_attention_layers=gated_attention_layers  # From config
            )
            print(f"🧠 Enhanced architecture: Perceiver + {dvp_layers}-layer DVP")
        else:
            self.dvp = None
            print(f"📎 Original architecture: Perceiver only (direct gated attention)")
        
        # Gated attention for text enhancement
        self.gated_attention = GatedCrossAttentionBlock(
            dim=dim,
            dim_head=dim // attention_heads,
            heads=attention_heads, 
            ff_mult=ff_mult,
            only_attend_immediate_media=True
        )
        
        # Cache for processed features
        self.layer_cache = {}
        
        # Store the expected dtype for consistent processing
        self._target_dtype = None
        self._activation_alert_printed = False
        
    def _ensure_dtype_consistency(self, tensor):
        """Ensure tensor has consistent dtype with the model"""
        if self._target_dtype is not None and tensor.dtype != self._target_dtype:
            return tensor.to(self._target_dtype)
        return tensor

    def _update_target_dtype(self, reference_tensor):
        """Update target dtype based on reference tensor"""
        if reference_tensor.dtype in [torch.float16, torch.bfloat16, torch.float32]:
            self._target_dtype = reference_tensor.dtype

    def _validate_input_dtype(self, tensor, component_name=""):
        """Validate input tensor dtype and warn about unsupported dtypes"""
        if tensor.dtype not in [torch.float16, torch.bfloat16, torch.float32]:
            print(f"[WARNING] {component_name} received unsupported dtype {tensor.dtype}. "
                  f"This may cause numerical instability. Consider using float16, bfloat16, or float32.")
        return tensor
        
    def clear_cache(self):
        """Clear processing cache"""
        self.layer_cache.clear()
        
    def reshape_llava_output_to_flamingo_format(
        self,
        concatenated_features: torch.Tensor,
        num_images_per_sample: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Reshape LLaVA's concatenated output to flamingo's (b, t, n, d) format.
        
        Args:
            concatenated_features: (batch_size, total_patches, dim) from LLaVA projector
            num_images_per_sample: (batch_size,) tensor with number of images per sample
        
        Returns:
            reshaped: (batch_size, actual_images, patches_per_image, dim) for flamingo
        """
        batch_size, total_patches, dim = concatenated_features.shape
        
        # Calculate actual patches per image from data (likely 730 with separator token)
        actual_patches_per_image = total_patches // 3 if total_patches == 2190 else self.patches_per_image + 1
        
        if self.debug:
            print(f"[DEBUG] Reshaping logic:")
            print(f"  Input shape: {concatenated_features.shape}")
            print(f"  Total patches: {total_patches}")
            print(f"  Expected patches per image: {self.patches_per_image}")
            print(f"  Actual patches per image (with separator): {actual_patches_per_image}")
        
        if num_images_per_sample is None:
            # Estimate images based on actual patch count
            estimated_images = total_patches // actual_patches_per_image
            num_images_per_sample = torch.full(
                (batch_size,), 
                estimated_images, 
                device=concatenated_features.device
            )
            if self.debug:
                print(f"  Estimated images: {estimated_images}")
        else:
            estimated_images = int(num_images_per_sample.max().item())
            if self.debug:
                print(f"  Provided images: {estimated_images}")
        
        # Create output tensor with actual_images (no padding yet)
        reshaped = torch.zeros(
            batch_size, estimated_images, self.patches_per_image, dim,
            dtype=concatenated_features.dtype,
            device=concatenated_features.device
        )
        
        if self.debug:
            print(f"  Output shape: {reshaped.shape} (actual images, no padding)")
            print(f"  Using {self.patches_per_image} patches per image (ignoring 730th separator token)")
        
        # Fill in the actual image data, using only 729 patches per image (ignore 730th)
        start_idx = 0
        for batch_idx in range(batch_size):
            num_images = int(num_images_per_sample[batch_idx].item())
            
            for img_idx in range(num_images):
                # Extract 729 patches, skip the 730th separator token
                end_idx = start_idx + self.patches_per_image  # Only take 729 patches
                if end_idx <= total_patches:
                    reshaped[batch_idx, img_idx] = concatenated_features[
                        batch_idx, start_idx:end_idx
                    ]
                start_idx += actual_patches_per_image  # Skip to next image (including separator)
            
            # Reset for next batch item
            start_idx = 0
        
        return reshaped
    
    def pad_perceiver_output_for_dvp(
        self,
        perceiver_output: torch.Tensor,
        num_images_per_sample: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad perceiver output to consistent max_images for DVP/gated attention.
        
        Args:
            perceiver_output: (batch, actual_images, num_latents, dim) from perceiver
            num_images_per_sample: (batch,) actual image counts
            
        Returns:
            padded_output: (batch, max_images, num_latents, dim) - padded to max_images
            attention_mask: (batch, max_images) - 1 for real, 0 for padded
        """
        batch_size, actual_images, num_latents, dim = perceiver_output.shape
        
        # Create padded tensor
        padded_output = torch.zeros(
            batch_size, self.max_images, num_latents, dim,
            dtype=perceiver_output.dtype,
            device=perceiver_output.device
        )
        
        # Create attention mask
        attention_mask = torch.zeros(batch_size, self.max_images, device=perceiver_output.device)
        
        if num_images_per_sample is None:
            # Assume all slots are filled for each batch item
            padded_output[:, :actual_images] = perceiver_output
            attention_mask[:, :actual_images] = 1.0
        else:
            # Fill based on actual image counts
            for batch_idx in range(batch_size):
                num_images = int(num_images_per_sample[batch_idx].item())
                num_images = min(num_images, actual_images, self.max_images)
                padded_output[batch_idx, :num_images] = perceiver_output[batch_idx, :num_images]
                attention_mask[batch_idx, :num_images] = 1.0
        
        if self.debug:
            print(f"[DEBUG] Perceiver padding:")
            print(f"  Input shape: {perceiver_output.shape}")
            print(f"  Padded shape: {padded_output.shape}")
            print(f"  Attention mask: {attention_mask[0].tolist()}")
        
        return padded_output, attention_mask
    
    def process_multimodal_features(
        self,
        concatenated_features: Union[torch.Tensor, List[torch.Tensor]],
        num_images_per_sample: Optional[torch.Tensor] = None,
        return_gated_layers: bool = True
    ) -> Tuple[torch.Tensor, Optional[Dict[int, torch.Tensor]]]:
        """
        Enhanced processing: Perceiver resampling + 28-layer DVP

        Args:
            concatenated_features: (batch_size, total_patches, dim)
            num_images_per_sample: Optional tensor with image counts per sample
            return_gated_layers: Whether to return intermediate layer outputs

        Returns:
            final_features: (batch_size, num_latents, dim) - Final processed features
            gated_layer_outputs: Dict of intermediate outputs for gated attention
        """
        # Check input features type
        if self.debug:
            print(f"[DEBUG] process_multimodal_features called with concatenated_features type: {type(concatenated_features)}")

        # Check for NaN/Inf in input (critical errors only)
        if isinstance(concatenated_features, torch.Tensor):
            if torch.isnan(concatenated_features).any() or torch.isinf(concatenated_features).any():
                print(f"[CRITICAL ERROR] NaN/Inf in INPUT FEATURES at start!")
                print(f"[CRITICAL ERROR] Shape: {concatenated_features.shape}")
                nan_count = torch.isnan(concatenated_features).sum()
                inf_count = torch.isinf(concatenated_features).sum()
                print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
                print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")

            # Only log input statistics when debug is enabled
            if self.debug:
                with torch.no_grad():
                    input_stats = concatenated_features.float()
                    print(f"[DEBUG] Input features: mean={input_stats.mean().item() if input_stats.mean().device.type != 'meta' else input_stats.mean():.6f}, "
                          f"std={input_stats.std().item() if input_stats.std().device.type != 'meta' else input_stats.std():.6f}, "
                          f"min={input_stats.min().item() if input_stats.min().device.type != 'meta' else input_stats.min():.6f}, "
                          f"max={input_stats.max().item() if input_stats.max().device.type != 'meta' else input_stats.max():.6f}")
        elif isinstance(concatenated_features, list):
            if self.debug:
                print(f"[DEBUG] Input list length: {len(concatenated_features)}")
            for i, feat in enumerate(concatenated_features):
                if torch.isnan(feat).any() or torch.isinf(feat).any():
                    print(f"[CRITICAL ERROR] NaN/Inf in feature {i}!")
                    print(f"[CRITICAL ERROR] Shape: {feat.shape}")

        # No normalization/clipping applied - using original projector features
        # The perceiver is robust enough to handle the raw feature range
        
        # Handle list-based input (per-image features)
        if isinstance(concatenated_features, list):
            if num_images_per_sample is None:
                raise ValueError("num_images_per_sample is required when providing list-based projector outputs.")

            if len(concatenated_features) == 0:
                raise ValueError("Received empty list of projector features.")

            reference_dim = concatenated_features[0].shape[-1]
            reference_patches = concatenated_features[0].shape[0]
            self.patches_per_image = reference_patches

            for idx, feat in enumerate(concatenated_features):
                if feat.shape[0] != reference_patches:
                    raise ValueError(
                        "Inconsistent number of patches detected across projector outputs. "
                        "Ensure all images are resized to the vision tower resolution. "
                        f"Mismatch at index {idx}: {feat.shape[0]} vs expected {reference_patches}."
                    )
                if feat.shape[-1] != reference_dim:
                    raise ValueError(
                        f"Projector output feature dimension mismatch at index {idx}: {feat.shape[-1]} vs {reference_dim}."
                    )

            batch_size = len(num_images_per_sample)

            collated = []
            cursor = 0
            for sample_idx, images_in_sample in enumerate(num_images_per_sample.tolist()):
                sample_feats = []
                for _ in range(images_in_sample):
                    if cursor >= len(concatenated_features):
                        break
                    sample_feats.append(concatenated_features[cursor])
                    cursor += 1

                if sample_feats:
                    sample_tensor = torch.stack(sample_feats, dim=0)  # (images_in_sample, patches, dim)
                    sample_tensor = sample_tensor.view(-1, reference_dim)  # flatten images
                else:
                    sample_tensor = torch.zeros(0, reference_dim, device=concatenated_features[0].device, dtype=concatenated_features[0].dtype)

                collated.append(sample_tensor)

            concatenated_features = torch.nn.utils.rnn.pad_sequence(
                collated,
                batch_first=True,
                padding_value=0.0
            )

        # Preserve original dtype for mixed precision support
        original_dtype = concatenated_features.dtype

        # Fix #5: Validate input dtype and update model target dtype
        self._update_target_dtype(concatenated_features)
        concatenated_features = self._validate_input_dtype(concatenated_features, "MultiModal Processor")

        # Stage 1: Reshape to flamingo format (batch, time, seq, dim)
        flamingo_format = self.reshape_llava_output_to_flamingo_format(
            concatenated_features, num_images_per_sample
        )

        self._log_activation_stats("perceiver.input_media", flamingo_format)

        # DEBUG: Check input to perceiver resampler for NaN/Inf
        if torch.isnan(flamingo_format).any() or torch.isinf(flamingo_format).any():
            print(f"[CRITICAL ERROR] NaN/Inf in PERCEIVER INPUT!")
            print(f"[CRITICAL ERROR] Shape: {flamingo_format.shape}")
            nan_count = torch.isnan(flamingo_format).sum()
            inf_count = torch.isinf(flamingo_format).sum()
            print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
            print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")
            print(f"[CRITICAL ERROR] This indicates the problem is BEFORE perceiver resampler!")

        # Enhanced debugging: Log perceiver input stats
        if self.debug:
            with torch.no_grad():
                input_stats = flamingo_format.float()
                print(f"[DEBUG] Perceiver input: mean={input_stats.mean().item() if input_stats.mean().device.type != 'meta' else input_stats.mean():.6f}, "
                      f"std={input_stats.std().item() if input_stats.std().device.type != 'meta' else input_stats.std():.6f}, "
                      f"min={input_stats.min().item() if input_stats.min().device.type != 'meta' else input_stats.min():.6f}, "
                      f"max={input_stats.max().item() if input_stats.max().device.type != 'meta' else input_stats.max():.6f}")
            print(f"[DEBUG] Perceiver input shape: {flamingo_format.shape} -> [batch, actual_images, patches_per_image, dim]")
            print(f"[DEBUG] No padding yet - will pad after perceiver processing")

        # Stage 2: Process through perceiver resampler (with actual images only)
        if self.debug:
            print(f"[DEBUG] Perceiver input dtype: {flamingo_format.dtype}")
        
        resampled_output = self.perceiver_resampler(flamingo_format)        # Enhanced debugging: Check perceiver output before DVP
        if torch.isnan(resampled_output).any() or torch.isinf(resampled_output).any():
            print(f"[CRITICAL ERROR] NaN/Inf in PERCEIVER OUTPUT!")
            print(f"[CRITICAL ERROR] Shape: {resampled_output.shape}")
            nan_count = torch.isnan(resampled_output).sum()
            inf_count = torch.isinf(resampled_output).sum()
            print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
            print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")

        # Log perceiver output stats
        if self.debug:
            with torch.no_grad():
                output_stats = resampled_output.float()
                print(f"[DEBUG] Perceiver output: mean={output_stats.mean().item() if output_stats.mean().device.type != 'meta' else output_stats.mean():.6f}, "
                      f"std={output_stats.std().item() if output_stats.std().device.type != 'meta' else output_stats.std():.6f}, "
                      f"min={output_stats.min().item() if output_stats.min().device.type != 'meta' else output_stats.min():.6f}, "
                      f"max={output_stats.max().item() if output_stats.max().device.type != 'meta' else output_stats.max():.6f}")

        self._log_activation_stats("perceiver.output_latents", resampled_output)
        
        # Handle perceiver output shape - might be (batch, time, num_latents, dim)
        # and we want (batch, num_latents, dim) for simple case or (batch, time, num_latents, dim) for DVP
        if resampled_output.dim() == 4:
            batch_size, time_steps, num_latents, dim = resampled_output.shape
            
            # If we're using DVP, pad to max_images for consistency
            if self.use_dvp and self.dvp is not None:
                # Pad the perceiver output for DVP processing
                resampled_output, dvp_attention_mask = self.pad_perceiver_output_for_dvp(
                    resampled_output, num_images_per_sample
                )
                if self.debug:
                    print(f"[DEBUG] After padding for DVP: {resampled_output.shape}")
            elif time_steps == 1:
                # (batch, 1, num_latents, dim) → (batch, num_latents, dim)
                resampled_output = resampled_output.squeeze(1)
            else:
                # (batch, time, num_latents, dim) - aggregate across time
                resampled_output = resampled_output.mean(dim=1)  # (batch, num_latents, dim)

        # Enhanced debugging: Check final DVP input
        if torch.isnan(resampled_output).any() or torch.isinf(resampled_output).any():
            print(f"[CRITICAL ERROR] NaN/Inf in DVP INPUT!")
            print(f"[CRITICAL ERROR] Shape: {resampled_output.shape}")
            nan_count = torch.isnan(resampled_output).sum()
            inf_count = torch.isinf(resampled_output).sum()
            print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
            print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")

        # Log final DVP input stats
        if self.debug:
            with torch.no_grad():
                final_input_stats = resampled_output.float()
                print(f"[DEBUG] DVP input (final): mean={final_input_stats.mean().item() if final_input_stats.mean().device.type != 'meta' else final_input_stats.mean():.6f}, "
                      f"std={final_input_stats.std().item() if final_input_stats.std().device.type != 'meta' else final_input_stats.std():.6f}, "
                      f"min={final_input_stats.min().item() if final_input_stats.min().device.type != 'meta' else final_input_stats.min():.6f}, "
                      f"max={final_input_stats.max().item() if final_input_stats.max().device.type != 'meta' else final_input_stats.max():.6f}")
        
        # Stage 3: Configurable deep processing
        if self.use_dvp and self.dvp is not None:
            # Fix #5: Validate input dtype before DVP processing
            self._update_target_dtype(resampled_output)
            resampled_output = self._validate_input_dtype(resampled_output, "DVP Input")

            # DEBUG: Check perceiver output before DVP
            if torch.isnan(resampled_output).any() or torch.isinf(resampled_output).any():
                print(f"[CRITICAL ERROR] NaN/Inf detected in PERCEIVER OUTPUT!")
                print(f"[CRITICAL ERROR] Shape: {resampled_output.shape}")
                nan_count = torch.isnan(resampled_output).sum()
                inf_count = torch.isinf(resampled_output).sum()
                print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
                print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")
                print(f"[CRITICAL ERROR] This indicates the problem is in PERCEIVER RESAMPLER!")
                raise ValueError("NaN/Inf detected in perceiver output before DVP.")

            # Enhanced mode: Deep processing through 28-layer DVP
            # Convert image-level mask (from padding) to token-level mask for DVP
            # dvp_attention_mask was created by pad_perceiver_output_for_dvp() above
            dvp_mask_for_transformer = None
            if 'dvp_attention_mask' in locals() and dvp_attention_mask is not None:
                # Convert image-level mask to token-level mask for DVP
                batch_size, max_images = dvp_attention_mask.shape
                # CRITICAL FIX: Get num_latents from correct dimension
                # resampled_output shape: (batch, max_images, num_latents, dim)
                num_latents = resampled_output.shape[2]  # Get num_latents from dimension 2
                # Expand mask: (batch, max_images) -> (batch, max_images * num_latents)
                dvp_mask_for_transformer = dvp_attention_mask.unsqueeze(2).expand(-1, -1, num_latents)
                dvp_mask_for_transformer = dvp_mask_for_transformer.reshape(batch_size, -1)  # (batch, max_images * num_latents)
                # Convert to attention mask format (0 for real tokens, -inf for padded)
                dvp_mask_for_transformer = torch.where(
                    dvp_mask_for_transformer.bool(),
                    0.0,
                    float('-inf')
                ).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            
            if return_gated_layers:
                final_features, gated_layer_outputs = self.dvp(
                    resampled_output.view(batch_size, -1, resampled_output.shape[-1]),  # Flatten for DVP
                    attention_mask=dvp_mask_for_transformer,  # Use the correctly converted mask
                    return_gated_layers=True
                )
            else:
                final_features = self.dvp(
                    resampled_output.view(batch_size, -1, resampled_output.shape[-1]),  # Flatten for DVP
                    attention_mask=dvp_mask_for_transformer,  # Use the correctly converted mask
                    return_gated_layers=False
                )
                gated_layer_outputs = None
        else:
            # Original mode: Direct use of perceiver output
            final_features = resampled_output
            # For original mode, we don't have intermediate layer outputs
            gated_layer_outputs = None
 
        # Stage 4: Apply temperature scaling (preserve dtype) - FIXED: clamp to prevent extreme values
        # DEBUG: Check features before temperature scaling
        if torch.isnan(final_features).any() or torch.isinf(final_features).any():
            print(f"[CRITICAL ERROR] NaN/Inf detected BEFORE temperature scaling!")
            print(f"[CRITICAL ERROR] Shape: {final_features.shape}")
            nan_count = torch.isnan(final_features).sum()
            inf_count = torch.isinf(final_features).sum()
            print(f"[CRITICAL ERROR] NaN count: {nan_count.item() if nan_count.device.type != 'meta' else nan_count}")
            print(f"[CRITICAL ERROR] Inf count: {inf_count.item() if inf_count.device.type != 'meta' else inf_count}")
            print(f"[CRITICAL ERROR] This indicates the problem is in DVP!")
            raise ValueError("NaN/Inf detected before final features output.")
        
        # Keep original perceiver output without any scaling
        final_features = final_features.to(original_dtype)
 
        # Keep gated layer outputs at their original scale (no temperature scaling)
        if return_gated_layers and gated_layer_outputs:
            scaled_gated_outputs = {}
            for layer_idx, features in gated_layer_outputs.items():
                # Ensure dtype consistency and gradient flow
                scaled_features = features.to(original_dtype)
                if features.requires_grad:
                    scaled_features = scaled_features.requires_grad_(True)
                scaled_gated_outputs[layer_idx] = scaled_features
            return final_features, scaled_gated_outputs

        return final_features, gated_layer_outputs
 
    def enhance_text_with_vision(
        self,
        text_embeddings: torch.Tensor,
        visual_features: torch.Tensor,
        media_locations: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Enhance text embeddings with processed visual features using gated attention.
        
        Args:
            text_embeddings: (batch_size, text_seq_len, dim)
            visual_features: (batch_size, num_latents, dim) - processed visual features
            media_locations: Optional media position indicators
        
        Returns:
            enhanced_text: (batch_size, text_seq_len, dim)
        """
        # Preserve original dtype for mixed precision support
        original_dtype = text_embeddings.dtype
        
        # Reshape visual features for gated attention
        # GatedCrossAttentionBlock expects media as (b, t, n, d)
        
        # Handle different possible shapes of visual_features
        if visual_features.dim() == 2:
            # If (num_latents, dim), add batch dimension
            visual_features = visual_features.unsqueeze(0)  # (1, num_latents, dim)
        
        if visual_features.dim() == 3:
            batch_size, num_latents, dim = visual_features.shape
            # Add time dimension (assuming single time step for processed features)
            visual_media_format = visual_features.unsqueeze(1)  # (b, 1, num_latents, d)
        elif visual_features.dim() == 4:
            # Already in (b, t, n, d) format
            visual_media_format = visual_features
        else:
            raise ValueError(f"Unexpected visual_features shape: {visual_features.shape}")
        
        # Inspect activations before gated attention
        self._log_activation_stats("gated_attention.text_embeddings", text_embeddings)
        self._log_activation_stats("gated_attention.visual_media", visual_media_format)

        # Use gated attention (preserving dtype consistency)
        enhanced_text = self.gated_attention(
            x=text_embeddings,
            media=visual_media_format.to(text_embeddings.dtype),
            media_locations=media_locations
        )
        
        # Ensure output matches input dtype
        return enhanced_text.to(original_dtype)
        
        return enhanced_text
    
    def forward(
        self,
        concatenated_features: torch.Tensor,
        text_embeddings: torch.Tensor,
        num_images_per_sample: Optional[torch.Tensor] = None,
        media_locations: Optional[torch.Tensor] = None,
        return_gated_layers: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[int, torch.Tensor]]]:
        """
        Full forward pass with enhanced visual processing
        
        Args:
            concatenated_features: (batch_size, total_patches, dim) from LLaVA projector
            text_embeddings: (batch_size, text_seq_len, dim)  
            num_images_per_sample: Optional image counts per sample
            media_locations: Optional media position indicators
            return_gated_layers: Whether to return intermediate layer outputs
        
        Returns:
            enhanced_text: Enhanced text embeddings
            final_visual_features: Final processed visual features
            gated_layer_outputs: Optional intermediate layer outputs
        """
        self._activation_alert_printed = False

        # Process visual features through deep transformer stack
        final_visual_features, gated_layer_outputs = self.process_multimodal_features(
            concatenated_features, 
            num_images_per_sample,
            return_gated_layers=return_gated_layers
        )
        
        # Enhance text with processed visual information
        enhanced_text = self.enhance_text_with_vision(
            text_embeddings, 
            final_visual_features, 
            media_locations
        )
        
        return enhanced_text, final_visual_features, gated_layer_outputs

    def _log_activation_stats(self, name: str, tensor: torch.Tensor) -> None:
        if tensor is None or not isinstance(tensor, torch.Tensor):
            return

        with torch.no_grad():
            data = tensor.detach()
            if data.is_sparse:
                data = data.coalesce().to_dense()
            data = data.float()

            total_elements = data.numel()
            if total_elements == 0:
                return

            finite_mask = torch.isfinite(data)
            finite_count = finite_mask.sum()
            nan_count = torch.isnan(data).sum()
            inf_count = torch.isinf(data).sum()
            if finite_count.device.type != 'meta':
                finite_count_val = finite_count.item()
                nan_count_val = nan_count.item()
                inf_count_val = inf_count.item()
            else:
                finite_count_val = finite_count
                nan_count_val = nan_count
                inf_count_val = inf_count

            if nan_count or inf_count:
                if not self._activation_alert_printed:
                    print(
                        f"[ActivationCheck] Non-finite activations in {name}: "
                        f"nan={nan_count}, inf={inf_count}, total={total_elements}"
                    )
                    if finite_count > 0:
                        finite_values = data[finite_mask]
                        mean_val = finite_values.mean().item()
                        std_val = finite_values.std(unbiased=False).item()
                        min_val = finite_values.min().item()
                        max_val = finite_values.max().item()
                        print(
                            f"[ActivationCheck] {name} finite stats: mean={mean_val:.6f}, "
                            f"std={std_val:.6f}, min={min_val:.6f}, max={max_val:.6f}"
                        )
                    self._activation_alert_printed = True


# Factory function for backward compatibility
def create_multi_image_processor(max_images: int = 20, use_dvp: bool = True, debug: bool = False) -> MultiImageProcessor:
    """
    Create a configurable multi-image processor for LLaVA-OneVision.
    
    Args:
        max_images: Maximum number of images per instance (sets num_media_embeds)
        use_dvp: Whether to use 28-layer DVP (True) or direct perceiver output (False)
        debug: Whether to enable debug output
    
    Returns:
        Multi-image processor with configurable architecture
    """
    return MultiImageProcessor(
        dim=3584,  # Qwen2 dimension
        num_latents=64,  # Perceiver output size
        max_images=max_images,
        patches_per_image=729,  # SigLIP patches (27x27)
        perceiver_depth=8,  # Initial processing depth
        attention_heads=28,  # Match Qwen2
        ff_mult=4,
        dvp_layers=28,  # Deep processing layers
        rms_norm_eps=1e-6,
        use_dvp=use_dvp,  # Configurable architecture
        debug=debug
    )


# Helper function to estimate number of images from concatenated features
def estimate_images_per_sample(
    concatenated_features: torch.Tensor, 
    patches_per_image: int = 729
) -> torch.Tensor:
    """
    Estimate number of images per sample from concatenated features.
    
    Args:
        concatenated_features: (batch_size, total_patches, dim)
        patches_per_image: Expected patches per image
        
    Returns:
        num_images: (batch_size,) tensor with estimated image counts
    """
    batch_size, total_patches, _ = concatenated_features.shape
    estimated_images = total_patches // patches_per_image
    return torch.full((batch_size,), estimated_images, dtype=torch.long)