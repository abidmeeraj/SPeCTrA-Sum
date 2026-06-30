import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class StableFeedForward(nn.Module):
    """Feed-forward network with pre-layernorm for stability."""

    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner_dim = dim * mult
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, inner_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(inner_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        # Clamp activations to prevent overflow in mixed precision
        clamp_limit = 30.0 if x.dtype == torch.float32 else 20.0
        x = torch.clamp(x, min=-clamp_limit, max=clamp_limit)
        x = self.activation(x)
        x = self.fc2(x)
        return x + residual


class StablePerceiverAttention(nn.Module):
    """Cross-attention block with query/key layernorm for improved stability."""

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8, debug: bool = True) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.debug = debug
        inner_dim = heads * dim_head

        self.latent_norm = nn.LayerNorm(dim)
        self.media_norm = nn.LayerNorm(dim)

        # Official Flamingo style: Direct Q/K/V projections without additional normalization
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.out_proj = nn.Linear(inner_dim, dim, bias=False)

        self.out_norm = nn.LayerNorm(dim)
        self.scale = dim_head ** -0.5

    def forward(self, media: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        Args:
            media: (batch, time, media_seq, dim)
            latents: (batch, time, num_latents, dim)
        Returns:
            Updated latents with same shape as input latents.
        """
        if self.debug:
            print(f"    [DEBUG] cross_attn: media dtype={media.dtype}, latents dtype={latents.dtype}")

        b, t, media_seq, dim = media.shape
        _, _, num_latents, _ = latents.shape
        bt = b * t

        media = rearrange(media, 'b t n d -> (b t) n d')
        latents = rearrange(latents, 'b t n d -> (b t) n d')

        media = self.media_norm(media)
        latents_norm = self.latent_norm(latents)

        if self.debug:
            print(f"    [DEBUG] After norms: media dtype={media.dtype}, latents_norm dtype={latents_norm.dtype}")

            # Debug: Check input to Q/K projections
            with torch.no_grad():
                latents_stats = latents_norm.float()
                media_stats = media.float()
                print(f"    [DEBUG] Input to Q projection: mean={latents_stats.mean().item():.6f}, std={latents_stats.std().item():.6f}")
                print(f"    [DEBUG] Input to K projection: mean={media_stats.mean().item():.6f}, std={media_stats.std().item():.6f}")

        q = self.to_q(latents_norm)
        k = self.to_k(media)
        v = self.to_v(media)

        if self.debug:
            # Debug: Check Q/K linear projection outputs (before projection normalization)
            q_lin_nan = torch.isnan(q).sum().item()
            k_lin_nan = torch.isnan(k).sum().item()
            q_lin_inf = torch.isinf(q).sum().item()
            k_lin_inf = torch.isinf(k).sum().item()

            if q_lin_nan > 0 or k_lin_nan > 0 or q_lin_inf > 0 or k_lin_inf > 0:
                print(f"    [ERROR] NaN/Inf in Q/K LINEAR PROJECTIONS: q_nan={q_lin_nan}, k_nan={k_lin_nan}, q_inf={q_lin_inf}, k_inf={k_lin_inf}")

                # Check projection parameters
                if hasattr(self.to_q, 'weight'):
                    q_weight_finite = torch.isfinite(self.to_q.weight).all().item()
                    print(f"    [DEBUG] Q projection weight finite: {q_weight_finite}")
                    if not q_weight_finite:
                        print(f"    [DEBUG] Q weight NaN: {torch.isnan(self.to_q.weight).sum().item()}, Inf: {torch.isinf(self.to_q.weight).sum().item()}")

                if hasattr(self.to_k, 'weight'):
                    k_weight_finite = torch.isfinite(self.to_k.weight).all().item()
                    print(f"    [DEBUG] K projection weight finite: {k_weight_finite}")
                    if not k_weight_finite:
                        print(f"    [DEBUG] K weight NaN: {torch.isnan(self.to_k.weight).sum().item()}, Inf: {torch.isinf(self.to_k.weight).sum().item()}")

            # Log Q/K linear projection stats
            with torch.no_grad():
                q_lin_stats = q.float()
                k_lin_stats = k.float()
                print(f"    [DEBUG] Q linear proj: mean={q_lin_stats.mean().item():.6f}, std={q_lin_stats.std().item():.6f}")
                print(f"    [DEBUG] K linear proj: mean={k_lin_stats.mean().item():.6f}, std={k_lin_stats.std().item():.6f}")

        # Official Flamingo style: No additional normalization on Q/K projections
        if self.debug:
            # Debug: Check Q/K after linear projections (no additional normalization)
            with torch.no_grad():
                q_stats = q.float()
                k_stats = k.float()
                print(f"    [DEBUG] Q/K after linear proj: q mean={q_stats.mean().item():.6f}, k mean={k_stats.mean().item():.6f}")
                print(f"    [DEBUG] Q/K after linear proj: q std={q_stats.std().item():.6f}, k std={k_stats.std().item():.6f}")

        if self.debug:
            print(f"    [DEBUG] QKV dtypes: q={q.dtype}, k={k.dtype}, v={v.dtype}")

            # Continuous monitoring: Check Q/K after projection normalization
            q_nan_proj = torch.isnan(q).sum().item()
            k_nan_proj = torch.isnan(k).sum().item()
            if q_nan_proj > 0 or k_nan_proj > 0:
                print(f"    [ERROR] NaN/Inf in Q/K after projection norm: q={q_nan_proj}, k={k_nan_proj}")

            # Add comprehensive QKV stats before NaN check (continuous monitoring)
            with torch.no_grad():
                q_stats = q.float()
                k_stats = k.float()
                v_stats = v.float()
                print(f"    [DEBUG] QKV stats after proj norm: q mean={q_stats.mean().item():.6f}, std={q_stats.std().item():.6f}")
                print(f"    [DEBUG] QKV stats after proj norm: k mean={k_stats.mean().item():.6f}, std={k_stats.std().item():.6f}")
                print(f"    [DEBUG] QKV stats: v mean={v_stats.mean().item():.6f}, std={v_stats.std().item():.6f}, min={v_stats.min().item():.6f}, max={v_stats.max().item():.6f}")

        # Continuous monitoring: Check for NaN/Inf in QKV before layer norm
        q_nan = torch.isnan(q).sum().item()
        k_nan = torch.isnan(k).sum().item()
        v_nan = torch.isnan(v).sum().item()
        q_inf = torch.isinf(q).sum().item()
        k_inf = torch.isinf(k).sum().item()
        v_inf = torch.isinf(v).sum().item()

        if self.debug:
            # Continuous monitoring: Log QKV stats before layer norm
            with torch.no_grad():
                q_stats = q.float()
                k_stats = k.float()
                v_stats = v.float()
                print(f"    [DEBUG] QKV before layer norm: q mean={q_stats.mean().item():.6f}, k mean={k_stats.mean().item():.6f}, v mean={v_stats.mean().item():.6f}")

        if q_nan > 0 or k_nan > 0 or v_nan > 0 or q_inf > 0 or k_inf > 0 or v_inf > 0:
            print(f"    [ERROR] NaN/Inf in Q: nan={q_nan}, inf={q_inf}")
            print(f"    [ERROR] NaN/Inf in K: nan={k_nan}, inf={k_inf}")
            print(f"    [ERROR] NaN/Inf in V: nan={v_nan}, inf={v_inf}")
            return latents

        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        # Add epsilon for stability
        q = F.layer_norm(q, (self.dim_head,), eps=1e-6)
        k = F.layer_norm(k, (self.dim_head,), eps=1e-6)

        # Check for NaN/Inf after layer norm
        q_nan_after = torch.isnan(q).sum().item()
        k_nan_after = torch.isnan(k).sum().item()
        if q_nan_after > 0 or k_nan_after > 0:
            print(f"    [ERROR] NaN/Inf in Q after layer_norm: nan={q_nan_after}")
            if self.debug:
                print(f"    [DEBUG] After layer_norm: q mean={q.mean().item():.6f}, k mean={k.mean().item():.6f}")

        q = q * self.scale
        if self.debug:
            print(f"    [DEBUG] After scaling (scale={self.scale:.6f}): q mean={q.mean().item():.6f}")

        # Use float32 for attention score calculation for stability
        with torch.autocast(device_type="cuda", dtype=torch.float32):
            attn_scores = torch.matmul(q, k.transpose(-1, -2))
            if self.debug:
                with torch.no_grad():
                    attn_stats = attn_scores.float()
                    print(f"    [DEBUG] attn_scores: mean={attn_stats.mean().item():.6f}, std={attn_stats.std().item():.6f}, min={attn_stats.min().item():.6f}, max={attn_stats.max().item():.6f}")

            # Check for NaN/Inf in attention scores
            attn_nan = torch.isnan(attn_scores).sum().item()
            if attn_nan > 0:
                print(f"    [ERROR] NaN/Inf in attn_scores: nan={attn_nan}")

            attn = attn_scores.softmax(dim=-1)

            if self.debug:
                # Continuous monitoring: Log attention weights stats
                with torch.no_grad():
                    attn_w_stats = attn.float()
                    print(f"    [DEBUG] attn_weights: mean={attn_w_stats.mean().item():.6f}, std={attn_w_stats.std().item():.6f}, min={attn_w_stats.min().item():.6f}, max={attn_w_stats.max().item():.6f}")

            # Check for NaN/Inf after softmax
            softmax_nan = torch.isnan(attn).sum().item()
            if softmax_nan > 0:
                print(f"    [ERROR] NaN/Inf after softmax: nan={softmax_nan}")

        # Cast back to original dtype
        out = torch.matmul(attn.to(v.dtype), v)

        if self.debug:
            # Continuous monitoring: Log output after attn@v
            with torch.no_grad():
                out_stats = out.float()
                print(f"    [DEBUG] After attn@v: mean={out_stats.mean().item():.6f}, std={out_stats.std().item():.6f}")

        # Check for NaN/Inf after attn@v
        out_nan = torch.isnan(out).sum().item()
        if out_nan > 0:
            print(f"    [ERROR] NaN/Inf after attn@v: nan={out_nan}")

        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.out_proj(out)

        if self.debug:
            # Continuous monitoring: Log output after out_proj
            with torch.no_grad():
                proj_stats = out.float()
                print(f"    [DEBUG] After out_proj: mean={proj_stats.mean().item():.6f}, std={proj_stats.std().item():.6f}")

        # Check for NaN/Inf after out_proj
        proj_nan = torch.isnan(out).sum().item()
        if proj_nan > 0:
            print(f"    [ERROR] NaN/Inf after out_proj: nan={proj_nan}")

        out = self.out_norm(out)

        out = rearrange(out, '(b t) n d -> b t n d', b=b, t=t)
        latents = rearrange(latents, '(b t) n d -> b t n d', b=b, t=t)

        return latents + out


class StablePerceiverLayer(nn.Module):
    def __init__(self, dim: int, dim_head: int, heads: int, ff_mult: int, debug: bool = False) -> None:
        super().__init__()
        self.cross_attn = StablePerceiverAttention(dim=dim, dim_head=dim_head, heads=heads, debug=debug)
        self.feedforward = StableFeedForward(dim=dim, mult=ff_mult)
        self.debug = debug

        # Fix #2: Add gate parameters for attention and feed-forward gating (as mentioned by user)
        self.attn_gate = nn.Parameter(torch.ones(1))  # Start close to identity
        self.ff_gate = nn.Parameter(torch.ones(1))    # Start close to identity

    def forward(self, media: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        # Check input latents before processing
        nan_count = torch.isnan(latents).sum().item()
        inf_count = torch.isinf(latents).sum().item()
        if nan_count > 0 or inf_count > 0:
            print(f"[ERROR] NaN/Inf in INPUT LATENTS: nan={nan_count}, inf={inf_count}")
            return latents


        # Apply attention with gating
        attn_output = self.cross_attn(media, latents)

        # Check attention output
        attn_nan = torch.isnan(attn_output).sum().item()
        attn_inf = torch.isinf(attn_output).sum().item()
        if attn_nan > 0 or attn_inf > 0:
            print(f"[ERROR] NaN/Inf in cross_attn OUTPUT: nan={attn_nan}, inf={attn_inf}")
            return latents

        attn_gate = torch.clamp(self.attn_gate.to(latents.dtype), min=-2.0, max=2.0)
        if self.debug:
            print(f"[DEBUG] attn_gate: {attn_gate.item():.6f}")

        # Check after attention residual
        residual_result = latents + attn_output * attn_gate
        residual_nan = torch.isnan(residual_result).sum().item()
        residual_inf = torch.isinf(residual_result).sum().item()
        if residual_nan > 0 or residual_inf > 0:
            print(f"[ERROR] NaN/Inf AFTER attn residual: nan={residual_nan}, inf={residual_inf}")
            return latents

        # Apply feed-forward with gating
        ff_output = self.feedforward(residual_result)

        # Check feed-forward output
        ff_nan = torch.isnan(ff_output).sum().item()
        ff_inf = torch.isinf(ff_output).sum().item()
        if ff_nan > 0 or ff_inf > 0:
            print(f"[ERROR] NaN/Inf in feedforward OUTPUT: nan={ff_nan}, inf={ff_inf}")
            return latents

        ff_gate = torch.clamp(self.ff_gate.to(latents.dtype), min=-2.0, max=2.0)
        if self.debug:
            print(f"[DEBUG] ff_gate: {ff_gate.item():.6f}")

        # Final layer output
        latents = residual_result + ff_output * ff_gate

        # Check final layer output
        final_nan = torch.isnan(latents).sum().item()
        final_inf = torch.isinf(latents).sum().item()
        if final_nan > 0 or final_inf > 0:
            print(f"[ERROR] NaN/Inf in layer OUTPUT: nan={final_nan}, inf={final_inf}")
            return latents

        return latents


class StablePerceiverResampler(nn.Module):
    """Perceiver resampler with improved stability, inspired by IDEFICS."""

    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        num_latents: int = 64,
        num_media_embeds: int = 4,
        ff_mult: int = 4,
        debug: bool = True,
    ) -> None:
        super().__init__()

        self.debug = debug

        # IDEFICS-style latent initialization - use ones with small scale for stability
        # Based on community research, this prevents NaN issues in perceiver resampler
        self.latents = nn.Parameter(torch.ones(num_latents, dim) * 0.02)  # IDEFICS-style initialization
        self.media_pos_emb = nn.Parameter(torch.zeros(num_media_embeds, 1, dim))

        # Debug: Print initial latent parameter stats
        if debug:
            with torch.no_grad():
                latent_param_stats = self.latents.float()
                print(f"[DEBUG] Latent parameters initialized: mean={latent_param_stats.mean().item():.6f}, "
                      f"std={latent_param_stats.std().item():.6f}, min={latent_param_stats.min().item():.6f}, "
                      f"max={latent_param_stats.max().item():.6f}")

        self.layers = nn.ModuleList([
            StablePerceiverLayer(dim=dim, dim_head=dim_head, heads=heads, ff_mult=ff_mult, debug=debug)
            for _ in range(depth)
        ])

        self.output_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.debug:
            print("[DEBUG] ========== StablePerceiverResampler Forward ==========")

        # Validate input dtype for numerical stability
        if x.dtype not in [torch.float16, torch.bfloat16, torch.float32]:
            print(f"[WARNING] PerceiverResampler received unsupported dtype {x.dtype}. "
                  f"This may cause numerical instability.")

        # Add debugging for input
        if self.debug:
            print(f"[DEBUG] Input shape: {x.shape}, dtype: {x.dtype}")
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"[ERROR] NaN/Inf in INPUT: nan={torch.isnan(x).sum().item()}, inf={torch.isinf(x).sum().item()}")
            return x  # Return early to avoid further processing

        # Compute comprehensive input statistics
        if self.debug:
            with torch.no_grad():
                input_stats = x.float()
                print(f"[DEBUG] Input OK: mean={input_stats.mean().item():.6f}, std={input_stats.std().item():.6f}, "
                      f"min={input_stats.min().item():.6f}, max={input_stats.max().item():.6f}")

        if x.ndim == 3:
            x = rearrange(x, 'b n d -> b 1 n d')

        b, t, *_ = x.shape

        # Ensure positional embeddings match input dtype
        pos_emb = self.media_pos_emb[:t]  # (t, 1, dim)
        pos_emb = pos_emb.unsqueeze(0)  # (1, t, 1, dim)
        pos_emb = pos_emb.to(x.dtype)

        # Debug positional embeddings
        if self.debug:
            with torch.no_grad():
                pos_stats = pos_emb.float()
                print(f"[DEBUG] pos_emb stats: mean={pos_stats.mean().item():.6f}, std={pos_stats.std().item():.6f}, "
                      f"min={pos_stats.min().item():.6f}, max={pos_stats.max().item():.6f}")

        x = x + pos_emb

        # Initial latents stats
        latents = repeat(self.latents, 'n d -> b t n d', b=b, t=t)
        latents = latents.to(x.dtype)

        if self.debug:
            with torch.no_grad():
                latent_stats = latents.float()
                print(f"[DEBUG] Initial latents: mean={latent_stats.mean().item():.6f}, std={latent_stats.std().item():.6f}, "
                      f"min={latent_stats.min().item():.6f}, max={latent_stats.max().item():.6f}")

        # Process through layers with detailed debugging
        for layer_idx, layer in enumerate(self.layers):
            if self.debug:
                print(f"\n[DEBUG] ---- Layer {layer_idx} ----")
                # Add comprehensive latents stats before each layer
                with torch.no_grad():
                    before_stats = latents.float()
                    print(f"[DEBUG] Latents before layer {layer_idx}: mean={before_stats.mean().item():.6f}, std={before_stats.std().item():.6f}, "
                          f"min={before_stats.min().item():.6f}, max={before_stats.max().item():.6f}")
            latents = layer(x, latents)

            # Check for NaN/Inf after each layer
            nan_count = torch.isnan(latents).sum().item()
            inf_count = torch.isinf(latents).sum().item()
            if nan_count > 0 or inf_count > 0:
                print(f"[ERROR] NaN/Inf AFTER layer {layer_idx}: nan={nan_count}, inf={inf_count}")
                break
            elif self.debug:
                with torch.no_grad():
                    layer_stats = latents.float()
                    print(f"[DEBUG] Latents after layer {layer_idx}: mean={layer_stats.mean().item():.6f}, std={layer_stats.std().item():.6f}, "
                          f"min={layer_stats.min().item():.6f}, max={layer_stats.max().item():.6f}")

        latents = self.output_norm(latents)

        # Final check
        nan_count = torch.isnan(latents).sum().item()
        inf_count = torch.isinf(latents).sum().item()
        if nan_count > 0 or inf_count > 0:
            print(f"[ERROR] NaN/Inf in FINAL OUTPUT: nan={nan_count}, inf={inf_count}")
        elif self.debug:
            with torch.no_grad():
                final_stats = latents.float()
                print(f"[DEBUG] Final output OK: mean={final_stats.mean().item():.6f}, std={final_stats.std().item():.6f}, "
                      f"min={final_stats.min().item():.6f}, max={final_stats.max().item():.6f}")

        return latents

