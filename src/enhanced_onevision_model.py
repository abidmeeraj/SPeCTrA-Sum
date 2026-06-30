#!/usr/bin/env python3
"""
Fixed Enhanced LlavaOnevisionForConditionalGeneration that works with current transformers version

This implementation uses a hook-based approach instead of trying to call non-existent internal methods.
"""

import sys
import os
from typing import List, Optional, Tuple, Union, Dict, Any
import hashlib
import torch
import torch.nn as nn
from transformers import LlavaOnevisionForConditionalGeneration
from transformers.models.llava_onevision.modeling_llava_onevision import LlavaOnevisionCausalLMOutputWithPast

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Handle both relative and absolute imports
try:
    from .multimodal_components_enhanced import MultiImageProcessor, create_multi_image_processor
    from .flamingo_config_utils import load_flamingo_config_from_file, normalize_flamingo_config
except ImportError:
    from src.multimodal_components_enhanced import MultiImageProcessor, create_multi_image_processor
    from src.flamingo_config_utils import load_flamingo_config_from_file, normalize_flamingo_config


class EnhancedLlavaOnevisionForConditionalGeneration(LlavaOnevisionForConditionalGeneration):
    """
    Enhanced LlavaOnevisionForConditionalGeneration with 28-layer DVP
    and gated attention mechanisms matching LLM processing depth.
    
    This implementation processes visual features through deep transformer layers
    to match the representational complexity of LLM features at gated attention points.
    """
    
    def __init__(self, config, flamingo_config: Optional[Dict[str, Any]] = None, 
                 config_path: str = None, loss_config: Optional[Dict[str, Any]] = None):
        """
        Initialize enhanced model with 28-layer DVP.
        
        Args:
            config: Model configuration
            flamingo_config: Optional flamingo configuration override
            config_path: Path to configuration file (can be passed via config._config_path)
            loss_config: Optional loss configuration (for salience head)
        """
        super().__init__(config)
        
        # Get config_path from config if not explicitly provided
        if config_path is None:
            config_path = getattr(config, '_config_path', "configs/image_text_config.json")
        
        # Get loss_config from config if not explicitly provided
        if loss_config is None:
            loss_config = getattr(config, '_loss_config', {"type": "causal_lm"})
        
        # Load flamingo configuration
        if flamingo_config is None:
            self.flamingo_config = load_flamingo_config_from_file(config_path)
        else:
            try:
                base_config = load_flamingo_config_from_file(config_path)
                base_config.update(flamingo_config)
                self.flamingo_config = base_config
            except Exception:
                self.flamingo_config = flamingo_config

        self.flamingo_config = normalize_flamingo_config(self.flamingo_config)
        
        self._flamingo_processing_enabled = self.flamingo_config.get("enable_flamingo_processing", True)

        # Initialize cache and hook handles BEFORE setup
        self._resampled_latents_cache = None
        self._cache_input_hash = None
        self._cached_multimodal_features = None
        self._cached_num_images = None
        self._images_present = False
        self._hook_handles = []
        self._visual_gated_outputs = {}  # Cache for DVP layer outputs
        self._projector_features_buffer = None
        self._projector_features_for_gating = None
        self._projector_features_buffer = None
        self._projector_features_for_gating = None
        self._perceiver_dtype_initialized = False  # Flag for lazy dtype correction

        # Always initialize gated_attention_layers (needed for hooks even if flamingo is disabled)
        self.gated_attention_layers = set(self.flamingo_config.get("gated_attention_layers", [4, 8, 12, 16, 20, 24]))

        # Ensure gated_attention_layers is always available (for backward compatibility)
        # This attribute is needed for hooks even if flamingo processing is disabled

        # Initialize enhanced flamingo components if enabled
        if self._flamingo_processing_enabled:
            self._init_flamingo_components()
            self._setup_hooks()
        
        # Initialize salience head for VarDPP loss if enabled
        self._init_salience_head(loss_config)
        
        # Initialize decoder adapter for global alignment loss if enabled
        self._init_decoder_adapter(loss_config)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Accept checkpoints saved with legacy visual_transformer module names."""
        legacy_keys = [
            key for key in list(state_dict.keys())
            if key.startswith(prefix) and ".visual_transformer" in key
        ]
        for key in legacy_keys:
            new_key = key.replace(".visual_transformer.", ".dvp.").replace(".visual_transformer", ".dvp")
            if new_key != key:
                state_dict[new_key] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _init_flamingo_components(self):
        """Initialize enhanced flamingo processor with 28-layer DVP."""
        try:
            max_images = self.flamingo_config.get("max_images", 10)
            num_latents = self.flamingo_config.get("num_latents", 64)
            perceiver_depth = self.flamingo_config.get("perceiver_depth", 8)
            ff_mult = self.flamingo_config.get("ff_mult", 4)
            dvp_layers = self.flamingo_config.get("dvp_layers", 28)
            use_dvp = self.flamingo_config.get("use_dvp", True)
            
            # CRITICAL FIX: Get target dtype from config if available to initialize perceiver correctly
            # Convert from string back to torch dtype
            target_dtype_str = getattr(self.config, '_target_dtype_str', 'torch.float32')
            if target_dtype_str == 'torch.bfloat16':
                target_dtype = torch.bfloat16
            elif target_dtype_str == 'torch.float16':
                target_dtype = torch.float16
            else:
                target_dtype = torch.float32
            
            # Get gated attention layers from config first (before initializing processor)
            gated_attention_layers_list = self.flamingo_config.get("gated_attention_layers", [4, 8, 12, 16, 20, 24])
            
            self.flamingo_processor = MultiImageProcessor(
                dim=self.config.text_config.hidden_size,
                num_latents=num_latents,
                max_images=max_images,
                patches_per_image=729,  # SigLIP standard
                perceiver_depth=perceiver_depth,
                attention_heads=self.config.text_config.num_attention_heads,
                ff_mult=ff_mult,
                dvp_layers=dvp_layers,
                rms_norm_eps=1e-6,
                use_dvp=use_dvp,
                debug=False,  # Set to True for debugging the normalization
                target_dtype=target_dtype,  # Pass target dtype for correct initialization
                gated_attention_layers=gated_attention_layers_list  # Pass gated layers to DVP
            )
            
            self.gated_attention_layers = set(gated_attention_layers_list)
            
            print(f"✅ Configurable flamingo components initialized:")
            print(f"   - Architecture mode: {'Enhanced (Perceiver + DVP)' if use_dvp else 'Original (Perceiver only)'}")
            print(f"   - Max images: {max_images}")
            print(f"   - Num latents: {num_latents}")
            print(f"   - Perceiver depth: {perceiver_depth}")
            if use_dvp:
                print(f"   - DVP layers: {dvp_layers}")
            print(f"   - Gated attention layers: {sorted(self.gated_attention_layers)}")
            
        except Exception as e:
            error_msg = f"❌ Failed to initialize flamingo components: {e}"
            print(error_msg)
            print(f"   Flamingo config: {self.flamingo_config}")
            import traceback
            traceback.print_exc()
            # Don't silently disable - raise the error so caller can handle it properly
            raise RuntimeError(f"Flamingo component initialization failed: {e}") from e
    
    def _init_salience_head(self, loss_config: Optional[Dict[str, Any]] = None):
        """
        Initialize image salience head for VarDPP loss.
        
        The salience head operates on SigLIP embeddings (not model internal features)
        so it's lightweight and separate from the main architecture.
        """
        # Check if VarDPP is enabled in loss config
        if loss_config is None:
            loss_config = {}
        
        vardpp_config = loss_config.get('vardpp', {})
        vardpp_enabled = loss_config.get('lambda_vardpp', 0.0) > 0 and vardpp_config.get('enable', True)
        
        if vardpp_enabled:
            # Import salience head (avoid circular import)
            try:
                from src.loss.vardpp_components import ImageSalienceHead
            except ImportError:
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                try:
                    from src.loss.vardpp_components import ImageSalienceHead
                except ImportError:
                    print("[WARNING] Could not import ImageSalienceHead. VarDPP will be disabled.")
                    self.salience_head = None
                    return
            
            # Get SigLIP embedding dimension (typically 1152 for SO400M)
            siglip_dim = 1152  # SigLIP-SO400M default
            hidden_dim = vardpp_config.get('salience_head_dim', 512)
            
            self.salience_head = ImageSalienceHead(
                image_feature_dim=siglip_dim,
                hidden_dim=hidden_dim,
                dropout=0.1
            )
            
            # Convert salience head to model's dtype (typically BFloat16 for training)
            # This ensures dtype consistency with SigLIP embeddings
            if hasattr(self, 'dtype') and self.dtype is not None:
                self.salience_head = self.salience_head.to(self.dtype)
                print(f"[SalienceHead] ✅ Initialized for VarDPP (input_dim={siglip_dim}, hidden_dim={hidden_dim}, dtype={self.dtype})")
            else:
                # Fallback: infer dtype from language model
                try:
                    model_dtype = next(self.language_model.parameters()).dtype
                    self.salience_head = self.salience_head.to(model_dtype)
                    print(f"[SalienceHead] ✅ Initialized for VarDPP (input_dim={siglip_dim}, hidden_dim={hidden_dim}, dtype={model_dtype})")
                except:
                    print(f"[SalienceHead] ✅ Initialized for VarDPP (input_dim={siglip_dim}, hidden_dim={hidden_dim})")
        else:
            self.salience_head = None
            # print("[SalienceHead] VarDPP disabled, salience head not initialized")

    def _init_decoder_adapter(self, loss_config: Optional[Dict[str, Any]] = None):
        """
        Initialize decoder adapter (g_text) for global image-text alignment loss.
        
        The decoder adapter projects decoder hidden states to SigLIP embedding space
        to enable contrastive learning between generated text and images.
        """
        # Check if global alignment is enabled in loss config
        if loss_config is None:
            loss_config = {}
        
        global_config = loss_config.get('global_alignment', {})
        global_enabled = loss_config.get('lambda_global', 0.0) > 0 and global_config.get('enable', True)
        
        if global_enabled:
            # Import decoder adapter (avoid circular import)
            try:
                from src.loss.decoder_adapter import DecoderAdapter
            except ImportError:
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                try:
                    from src.loss.decoder_adapter import DecoderAdapter
                except ImportError:
                    print("[WARNING] Could not import DecoderAdapter. Global alignment will be disabled.")
                    self.decoder_adapter = None
                    return
            
            # Get decoder hidden dimension from language model config
            decoder_hidden_dim = self.config.text_config.hidden_size  # e.g., 3584 for Qwen2-7B
            siglip_dim = 1152  # SigLIP-SO400M embedding dimension
            dropout = global_config.get('adapter_dropout', 0.1)
            
            self.decoder_adapter = DecoderAdapter(
                decoder_hidden_dim=decoder_hidden_dim,
                siglip_dim=siglip_dim,
                dropout=dropout
            )
            
            # Convert decoder adapter to model's dtype (typically BFloat16 for training)
            if hasattr(self, 'dtype') and self.dtype is not None:
                self.decoder_adapter = self.decoder_adapter.to(self.dtype)
                print(f"[DecoderAdapter] ✅ Initialized for global alignment (decoder_dim={decoder_hidden_dim}, siglip_dim={siglip_dim}, dtype={self.dtype})")
            else:
                # Fallback: infer dtype from language model
                try:
                    model_dtype = next(self.language_model.parameters()).dtype
                    self.decoder_adapter = self.decoder_adapter.to(model_dtype)
                    print(f"[DecoderAdapter] ✅ Initialized for global alignment (decoder_dim={decoder_hidden_dim}, siglip_dim={siglip_dim}, dtype={model_dtype})")
                except:
                    print(f"[DecoderAdapter] ✅ Initialized for global alignment (decoder_dim={decoder_hidden_dim}, siglip_dim={siglip_dim})")
        else:
            self.decoder_adapter = None
            # print("[DecoderAdapter] Global alignment disabled, decoder adapter not initialized")

    def _reinitialize_perceiver_components(self):
        """Reinitialize ALL perceiver components after model loading to prevent corruption."""
        if hasattr(self, 'flamingo_processor') and hasattr(self.flamingo_processor, 'perceiver_resampler'):
            perceiver = self.flamingo_processor.perceiver_resampler
            
            # Skip reinitialization for official perceiver implementation but ensure correct dtype
            if hasattr(perceiver, 'perceiver'):  # OfficialPerceiverAdapter
                model_dtype = next(self.parameters()).dtype
                model_device = next(self.parameters()).device

                if hasattr(perceiver, 'reset_parameters'):
                    perceiver.reset_parameters()
                else:
                    official = perceiver.perceiver
                    with torch.no_grad():
                        official.latents.data.normal_(mean=0.0, std=1e-3)
                        official.media_pos_emb.data.zero_()
                        official.norm.weight.data.fill_(1.0)
                        official.norm.bias.data.zero_()

                        for layer_idx, (attn, ff) in enumerate(official.layers):

                            attn.norm_media.weight.data.fill_(1.0)
                            attn.norm_media.bias.data.zero_()
                            attn.norm_latents.weight.data.fill_(1.0)
                            attn.norm_latents.bias.data.zero_()

                            nn.init.xavier_uniform_(attn.to_q.weight, gain=0.02)
                            nn.init.xavier_uniform_(attn.to_kv.weight, gain=0.02)
                            nn.init.xavier_uniform_(attn.to_out.weight, gain=0.02)
                            if attn.to_q.bias is not None:
                                attn.to_q.bias.data.zero_()
                            if attn.to_kv.bias is not None:
                                attn.to_kv.bias.data.zero_()
                            if attn.to_out.bias is not None:
                                attn.to_out.bias.data.zero_()

                            ff_ln = ff[0]
                            ff_ln.weight.data.fill_(1.0)
                            ff_ln.bias.data.zero_()

                            ff_first = ff[1]
                            nn.init.xavier_uniform_(ff_first.weight, gain=0.02)
                            if ff_first.bias is not None:
                                ff_first.bias.data.zero_()

                            ff_second = ff[3]
                            nn.init.xavier_uniform_(ff_second.weight, gain=0.02)
                            if ff_second.bias is not None:
                                ff_second.bias.data.zero_()

                            attn.norm_media.to(dtype=model_dtype, device=model_device)
                            attn.norm_latents.to(dtype=model_dtype, device=model_device)
                            attn.to_q.to(dtype=model_dtype, device=model_device)
                            attn.to_kv.to(dtype=model_dtype, device=model_device)
                            attn.to_out.to(dtype=model_dtype, device=model_device)
                            ff_ln.to(dtype=model_dtype, device=model_device)
                            ff_first.to(dtype=model_dtype, device=model_device)
                            ff_second.to(dtype=model_dtype, device=model_device)

                if hasattr(perceiver, 'set_dtype_and_device'):
                    perceiver.set_dtype_and_device(model_dtype, model_device)
                else:
                    perceiver.perceiver = perceiver.perceiver.to(dtype=model_dtype, device=model_device)

                print(f"[INFO] ✅ Official perceiver reinitialized (dtype={perceiver.perceiver.latents.dtype}, device={perceiver.perceiver.latents.device})")
                return
            
            device = perceiver.latents.device
            dtype = perceiver.latents.dtype

            with torch.no_grad():
                # 1. REINITIALIZE LATENTS (IDEFICS-style)
                num_latents = perceiver.latents.shape[0]
                dim = perceiver.latents.shape[1]
                old_latents = perceiver.latents.clone()

                perceiver.latents.data = torch.ones(num_latents, dim, device=device, dtype=dtype) * 1e-6
                print(f"[INFO] ✅ Latents: {num_latents}x{dim} → ones * 1e-6")
                # Check if tensors are on actual device (not meta) before calling .item()
                if old_latents.device.type != 'meta' and perceiver.latents.device.type != 'meta':
                    print(f"[INFO]    Before: mean={old_latents.mean().item():.6f}, max={old_latents.max().item():.6f}")
                    print(f"[INFO]    After:  mean={perceiver.latents.mean().item():.6f}, max={perceiver.latents.max().item():.6f}")
                else:
                    print(f"[INFO]    Before/After: Tensors on meta device, skipping stats")

                # 2. REINITIALIZE POSITIONAL EMBEDDINGS
                if hasattr(perceiver, 'media_pos_emb'):
                    old_pos_emb = perceiver.media_pos_emb.clone()
                    perceiver.media_pos_emb.data.zero_()
                    print(f"[INFO] ✅ Media pos emb: reset to zero")
                    if old_pos_emb.device.type != 'meta':
                        print(f"[INFO]    Before: mean={old_pos_emb.mean().item():.6f}, max={old_pos_emb.max().item():.6f}")
                    else:
                        print(f"[INFO]    Before: Tensor on meta device, skipping stats")

                # 3. REINITIALIZE ALL LAYER COMPONENTS
                for layer_idx, layer in enumerate(perceiver.layers):
                    print(f"[INFO] 🔄 Reinitializing layer {layer_idx}...")

                    # Reinitialize attention components
                    attn = layer.cross_attn
                    old_q_weight = attn.to_q.weight.clone()
                    old_k_weight = attn.to_k.weight.clone()
                    old_v_weight = attn.to_v.weight.clone()

                    # Xavier uniform initialization for QKV (standard for attention)
                    nn.init.xavier_uniform_(attn.to_q.weight)
                    nn.init.xavier_uniform_(attn.to_k.weight)
                    nn.init.xavier_uniform_(attn.to_v.weight)

                    print(f"[INFO]    QKV weights: xavier_uniform")
                    # Check device before calling .item()
                    if old_q_weight.device.type != 'meta' and attn.to_q.weight.device.type != 'meta':
                        print(f"[INFO]    Q before: mean={old_q_weight.mean().item():.6f}, after: {attn.to_q.weight.mean().item():.6f}")
                    else:
                        print(f"[INFO]    Q: Tensors on meta device, skipping stats")

                    # Zero out biases if they exist
                    if attn.to_q.bias is not None:
                        attn.to_q.bias.data.zero_()
                    if attn.to_k.bias is not None:
                        attn.to_k.bias.data.zero_()
                    if attn.to_v.bias is not None:
                        attn.to_v.bias.data.zero_()

                    # Reinitialize output projection
                    if hasattr(attn, 'out_proj'):
                        old_out_weight = attn.out_proj.weight.clone()
                        nn.init.xavier_uniform_(attn.out_proj.weight)
                        print(f"[INFO]    Out proj: xavier_uniform")

                    # Reinitialize Q/K projection normalization (critical for stability)
                    if hasattr(attn, 'q_norm'):
                        attn.q_norm.weight.data.fill_(1.0)
                        print(f"[INFO]    Q norm: weight=1.0")

                    if hasattr(attn, 'k_norm'):
                        attn.k_norm.weight.data.fill_(1.0)
                        print(f"[INFO]    K norm: weight=1.0")


                    # Reset gate parameters to zero for gradual learning (IDEFICS approach)
                    if hasattr(layer, 'attn_gate'):
                        layer.attn_gate.data.fill_(0.0)  # Start at zero for gradual learning
                    if hasattr(layer, 'ff_gate'):
                        layer.ff_gate.data.fill_(0.0)    # Start at zero for gradual learning
                    print(f"[INFO]    Gates: reset to 0.0")

                print(f"[INFO] 🎉 Perceiver reinitialization complete!")

    def _reinitialize_dvp(self):
        """Reinitialize DVP components after model loading to prevent corruption."""
        if hasattr(self, 'flamingo_processor') and hasattr(self.flamingo_processor, 'dvp') and self.flamingo_processor.dvp is not None:
            print("[INFO] 🔧 Reinitializing DVP components after model loading...")

            vt = self.flamingo_processor.dvp

            # Check if DVP has layers attribute
            if not hasattr(vt, 'layers') or not vt.layers:
                print(f"[WARNING] DVP has no layers to reinitialize")
                return

            device = vt.layers[0].input_layernorm.weight.device
            dtype = vt.layers[0].input_layernorm.weight.dtype

            with torch.no_grad():
                print(f"[INFO] DVP: {vt.num_layers} layers x {vt.hidden_size} dim")

                for layer_idx, layer in enumerate(vt.layers):
                    # Condense per-layer logs; keep essential init only

                    # Reinitialize RMSNorm layers (weight=1.0, RMSNorm doesn't have bias)
                    layer.input_layernorm.weight.data.fill_(1.0)
                    layer.post_attention_layernorm.weight.data.fill_(1.0)
                    # Optional verbose init prints can be re-enabled if needed

                    # Reinitialize self-attention QKV projection
                    old_qkv_weight = layer.self_attn.qkv_proj.weight.clone()
                    nn.init.xavier_uniform_(layer.self_attn.qkv_proj.weight)

                    # Zero out bias
                    if layer.self_attn.qkv_proj.bias is not None:
                        layer.self_attn.qkv_proj.bias.data.zero_()

                    # Reinitialize output projection
                    old_out_weight = layer.self_attn.out_proj.weight.clone()
                    nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)

                    if layer.self_attn.out_proj.bias is not None:
                        layer.self_attn.out_proj.bias.data.zero_()

                    # Reinitialize feedforward layers (gate, up, down projections)
                    if hasattr(layer, 'gate_proj'):
                        old_gate_weight = layer.gate_proj.weight.clone()
                        nn.init.xavier_uniform_(layer.gate_proj.weight)

                        if hasattr(layer.gate_proj, 'bias') and layer.gate_proj.bias is not None:
                            layer.gate_proj.bias.data.zero_()

                    if hasattr(layer, 'up_proj'):
                        old_up_weight = layer.up_proj.weight.clone()
                        nn.init.xavier_uniform_(layer.up_proj.weight)

                        if hasattr(layer.up_proj, 'bias') and layer.up_proj.bias is not None:
                            layer.up_proj.bias.data.zero_()

                    if hasattr(layer, 'down_proj'):
                        old_down_weight = layer.down_proj.weight.clone()
                        nn.init.xavier_uniform_(layer.down_proj.weight)

                        if hasattr(layer.down_proj, 'bias') and layer.down_proj.bias is not None:
                            layer.down_proj.bias.data.zero_()
                    
                    # CRITICAL FIX: Reset gate parameters to zero (matching perceiver approach)
                    # This prevents garbage values from meta device causing NaN
                    if hasattr(layer, 'attn_gate'):
                        layer.attn_gate.data.fill_(0.0)  # Start at zero for gradual learning
                    if hasattr(layer, 'ff_gate'):
                        layer.ff_gate.data.fill_(0.0)    # Start at zero for gradual learning
                    # Keep one final summary at end

                # Reinitialize final normalization layer
                if hasattr(vt, 'norm') and isinstance(vt.norm, nn.Module) and hasattr(vt.norm, 'weight'):
                    vt.norm.weight.data.fill_(1.0)
                if hasattr(vt.norm, 'bias') and vt.norm.bias is not None:
                    vt.norm.bias.data.zero_()

                print(f"[INFO] 🎉 DVP reinitialization complete!")
    
    def _reinitialize_gated_attention(self):
        """Reinitialize GatedCrossAttentionBlock to prevent garbage values from meta device."""
        if hasattr(self, 'flamingo_processor') and hasattr(self.flamingo_processor, 'gated_attention') and self.flamingo_processor.gated_attention is not None:
            print("[INFO] 🔧 Reinitializing GatedCrossAttentionBlock after model loading...")
            
            gated = self.flamingo_processor.gated_attention
            
            with torch.no_grad():
                # Initialize gate parameters to small positive value (0.1) instead of zero
                # This allows visual features to flow through from the start while still
                # being learnable. Starting at 0.0 causes vanishing gradients in the DVP.
                gate_init_value = 0.1
                if hasattr(gated, 'attn_gate'):
                    gated.attn_gate.data.fill_(gate_init_value)
                
                if hasattr(gated, 'ff_gate'):
                    gated.ff_gate.data.fill_(gate_init_value)
                
                # Reinitialize attention weights (MaskedCrossAttention)
                if hasattr(gated, 'attn'):
                    attn = gated.attn
                    
                    # Reinitialize attention projection layers
                    if hasattr(attn, 'to_q') and hasattr(attn.to_q, 'weight'):
                        nn.init.xavier_uniform_(attn.to_q.weight, gain=0.02)
                        if hasattr(attn.to_q, 'bias') and attn.to_q.bias is not None:
                            attn.to_q.bias.data.zero_()
                    
                    if hasattr(attn, 'to_kv') and hasattr(attn.to_kv, 'weight'):
                        nn.init.xavier_uniform_(attn.to_kv.weight, gain=0.02)
                        if hasattr(attn.to_kv, 'bias') and attn.to_kv.bias is not None:
                            attn.to_kv.bias.data.zero_()
                    
                    if hasattr(attn, 'to_out') and hasattr(attn.to_out, 'weight'):
                        nn.init.xavier_uniform_(attn.to_out.weight, gain=0.02)
                        if hasattr(attn.to_out, 'bias') and attn.to_out.bias is not None:
                            attn.to_out.bias.data.zero_()
                    
                    # Reinitialize norms if they exist
                    if hasattr(attn, 'norm') and hasattr(attn.norm, 'weight'):
                        attn.norm.weight.data.fill_(1.0)
                        if hasattr(attn.norm, 'bias') and attn.norm.bias is not None:
                            attn.norm.bias.data.zero_()
                
                # Reinitialize feed-forward network
                if hasattr(gated, 'ff'):
                    ff = gated.ff
                    # FeedForward typically has: net = nn.Sequential(LayerNorm, Linear, GELU, Linear)
                    for idx, layer in enumerate(ff):
                        if isinstance(layer, nn.Linear):
                            nn.init.xavier_uniform_(layer.weight, gain=0.02)
                            if layer.bias is not None:
                                layer.bias.data.zero_()
                        elif isinstance(layer, (nn.LayerNorm, nn.RMSNorm)) or (hasattr(layer, 'weight') and hasattr(layer, 'normalized_shape')):
                            if hasattr(layer, 'weight'):
                                layer.weight.data.fill_(1.0)
                            if hasattr(layer, 'bias') and layer.bias is not None:
                                layer.bias.data.zero_()
                
                print(f"[INFO] ✅ GatedCrossAttentionBlock reinitialized")
    
    def _reinitialize_salience_head(self):
        """Reinitialize salience head to prevent garbage values from meta device."""
        if hasattr(self, 'salience_head') and self.salience_head is not None:
            print("[INFO] 🔧 Reinitializing salience head after model loading...")
            
            model_dtype = next(self.parameters()).dtype
            model_device = next(self.parameters()).device
            
            with torch.no_grad():
                # Reinitialize all linear layers in the projector
                # Using updated initialization for effective learning:
                # - Higher gain (0.5) for meaningful gradient flow
                # - Output bias of 0.1 to shift initial probabilities away from 0.5
                for module in self.salience_head.projector.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight, gain=0.5)
                        if module.bias is not None:
                            # Output layer has out_features=1
                            if module.out_features == 1:
                                nn.init.constant_(module.bias, 0.1)
                            else:
                                nn.init.zeros_(module.bias)
            
            # Ensure correct dtype and device
            self.salience_head = self.salience_head.to(dtype=model_dtype, device=model_device)
            
            print(f"[INFO] ✅ Salience head reinitialized (dtype={model_dtype}, device={model_device})")

    def _reinitialize_decoder_adapter(self):
        """Reinitialize decoder adapter to prevent garbage values from meta device."""
        if hasattr(self, 'decoder_adapter') and self.decoder_adapter is not None:
            print("[INFO] 🔧 Reinitializing decoder adapter after model loading...")
            
            model_dtype = next(self.parameters()).dtype
            model_device = next(self.parameters()).device
            
            with torch.no_grad():
                # Reinitialize all modules in the projection
                # Using improved initialization for effective learning (higher gain)
                for module in self.decoder_adapter.projection.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight, gain=0.5)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)
                    elif isinstance(module, nn.LayerNorm):
                        nn.init.ones_(module.weight)
                        nn.init.zeros_(module.bias)
            
            # Ensure correct dtype and device
            self.decoder_adapter = self.decoder_adapter.to(dtype=model_dtype, device=model_device)
            
            print(f"[INFO] ✅ Decoder adapter reinitialized (dtype={model_dtype}, device={model_device})")

    def _setup_hooks(self):
        """Set up forward hooks for gated attention injection."""
        layers = None
        
        # Try different possible paths to language model layers
        possible_paths = [
            ('language_model', 'model', 'layers'),
            ('language_model', 'layers'), 
            ('text_model', 'layers'),
            ('llm', 'layers'),
            ('qwen', 'layers'),
            ('transformer', 'layers'),
            ('model', 'layers')
        ]
        
        for path in possible_paths:
            try:
                current = self
                for attr in path:
                    current = getattr(current, attr)
                layers = current
                print(f"✅ Found language model layers at: {'.'.join(path)} ({len(layers)} layers)")
                break
            except AttributeError:
                continue
        
        if layers is None:
            print("⚠️ Warning: Could not find language model layers for hooks")
            print("Available top-level attributes:", [attr for attr in dir(self) if not attr.startswith('_')][:10])
            return
            
        # Hook into language model layers for gated attention
        hooks_added = 0
        for layer_idx, layer in enumerate(layers):
            real_layer_idx = layer_idx + 1
            if real_layer_idx in self.gated_attention_layers:
                handle = layer.register_forward_hook(
                    lambda module, input, output, idx=real_layer_idx: self._gated_attention_hook(module, input, output, idx)
                )
                self._hook_handles.append(handle)
                hooks_added += 1
        
        print(f"✅ Added {hooks_added} gated attention hooks to layers: {sorted(self.gated_attention_layers)}")

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        vision_feature_layer: Optional[Union[int, List[int]]] = None,
        vision_feature_select_strategy: Optional[str] = None,
        vision_aspect_ratio: Optional[str] = None,
        batch_num_images: Optional[torch.LongTensor] = None,
    ):
        """Cache projector outputs so both base model and flamingo reuse them."""

        if self._projector_features_buffer is not None:
            return self._projector_features_buffer

        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        vision_feature_select_strategy = (
            vision_feature_select_strategy
            if vision_feature_select_strategy is not None
            else self.config.vision_feature_select_strategy
        )
        vision_aspect_ratio = (
            vision_aspect_ratio if vision_aspect_ratio is not None else self.config.vision_aspect_ratio
        )

        image_features = self.model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            vision_aspect_ratio=vision_aspect_ratio,
            batch_num_images=batch_num_images,
        )

        # Ensure features match model dtype for flamingo processing
        if self._flamingo_processing_enabled and image_features is not None:
            model_dtype = next(self.parameters()).dtype
            if isinstance(image_features, list):
                image_features = [f.to(model_dtype) if f.dtype != model_dtype else f 
                                 for f in image_features]
            elif isinstance(image_features, torch.Tensor) and image_features.dtype != model_dtype:
                image_features = image_features.to(model_dtype)
            self._projector_features_buffer = image_features
        elif self._flamingo_processing_enabled:
            self._projector_features_buffer = image_features

        return image_features

    def _prepare_projector_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: Optional[torch.Tensor] = None,
        vision_feature_layer: Optional[Union[int, List[int]]] = None,
        vision_feature_select_strategy: Optional[str] = None,
        vision_aspect_ratio: Optional[str] = None,
        batch_num_images: Optional[torch.LongTensor] = None,
    ):
        """Run projector once (buckets images by sample) and stage tensors for flamingo."""

        # Reset buffers before reuse
        self._projector_features_buffer = None
        self._projector_features_for_gating = None

        if image_sizes is None:
            raise ValueError("image_sizes must be provided to compute projector features.")

        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        vision_feature_select_strategy = (
            vision_feature_select_strategy
            if vision_feature_select_strategy is not None
            else self.config.vision_feature_select_strategy
        )
        vision_aspect_ratio = (
            vision_aspect_ratio if vision_aspect_ratio is not None else self.config.vision_aspect_ratio
        )

        projector_features = self.model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            vision_aspect_ratio=vision_aspect_ratio,
            batch_num_images=batch_num_images,
        )

        self._projector_features_buffer = projector_features

        if (not self._flamingo_processing_enabled or projector_features is None or
                len(projector_features) == 0 or not self._cached_num_images):
            return

        processed_features = []
        feature_dim = self.config.text_config.hidden_size
        patches_per_image = None

        for idx, feats in enumerate(projector_features):
            if feats.dim() == 1:
                total_elements = feats.numel()
                if total_elements % feature_dim != 0:
                    raise ValueError(
                        "Flattened projector output length is not divisible by hidden size. "
                        f"Index {idx}: length={total_elements}, hidden={feature_dim}."
                    )
                inferred_patches = total_elements // feature_dim
                feats = feats.view(inferred_patches, feature_dim)
            elif feats.dim() == 2:
                inferred_patches = feats.shape[0]
                if feats.shape[1] != feature_dim:
                    raise ValueError(
                        f"Unexpected feature dimension at index {idx}: {feats.shape[1]} vs {feature_dim}."
                    )
            else:
                raise ValueError(
                    f"Unexpected projector feature rank {feats.dim()} at index {idx}."
                )

            if patches_per_image is None:
                patches_per_image = inferred_patches
            elif inferred_patches != patches_per_image:
                raise ValueError(
                    "Projector outputs have inconsistent patch counts (AnyRes detected). "
                    "Ensure all images are preprocessed to a uniform resolution before training. "
                    f"Mismatch at index {idx}: {inferred_patches} vs expected {patches_per_image}."
                )

            processed_features.append(feats)

        batch_size = len(self._cached_num_images)
        if batch_size == 0:
            return

        max_images = max(self._cached_num_images)
        if max_images == 0:
            return

        total_patches = max_images * patches_per_image
        device = processed_features[0].device
        dtype = processed_features[0].dtype

        collated = torch.zeros(
            batch_size,
            total_patches,
            feature_dim,
            device=device,
            dtype=dtype,
        )

        cursor = 0
        for sample_idx, images_in_sample in enumerate(self._cached_num_images):
            for image_offset in range(images_in_sample):
                if cursor >= len(processed_features):
                    break
                feats = processed_features[cursor]
                start = image_offset * patches_per_image
                end = start + patches_per_image
                collated[sample_idx, start:end] = feats
                cursor += 1

        self._projector_features_for_gating = collated
    def _gated_attention_hook(self, module, input, output, layer_idx):
        """
        Enhanced forward hook to inject gated attention using cached DVP layer outputs.
        
        ENHANCED APPROACH:
        - Uses processed visual features from 28-layer DVP
        - Matches LLM processing depth at gated attention injection points
        - Provides better feature alignment for multimodal understanding
        """
        
        # Check if flamingo processing is enabled and images are present
        if not self._flamingo_processing_enabled or not getattr(self, '_images_present', False):
            return output  # Skip gated attention when no images
            
        try:
            # Get the hidden states (first element of output tuple)
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # CRITICAL: Check if text embeddings are already NaN (from previous layer or LLM)
            if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
                nan_count = torch.isnan(hidden_states).sum().item()
                inf_count = torch.isinf(hidden_states).sum().item()
                raise RuntimeError(
                    f"❌ FATAL: Text embeddings are NaN/Inf at LLM layer {layer_idx}!\n"
                    f"   NaN count: {nan_count}/{hidden_states.numel()}\n"
                    f"   Inf count: {inf_count}/{hidden_states.numel()}\n"
                    f"   Shape: {hidden_states.shape}\n"
                    f"   This indicates:\n"
                    f"   1. A previous gated attention layer (layer {layer_idx-1} or earlier) injected NaN, OR\n"
                    f"   2. The LLM itself has numerical issues\n"
                    f"   Check DVP gates, gated attention implementation, and previous layer outputs."
                )
            
            # Ensure we have visual features for this layer; recompute on demand if needed.
            if layer_idx not in self._visual_gated_outputs:
                recomputed = self._recompute_visual_features_for_layer(layer_idx, hidden_states.dtype)
                if recomputed is None:
                    return output
                visual_features = recomputed
            else:
                visual_features = self._visual_gated_outputs[layer_idx]
                if visual_features.grad_fn is None or visual_features.dtype != hidden_states.dtype:
                    recomputed = self._recompute_visual_features_for_layer(layer_idx, hidden_states.dtype)
                    if recomputed is None:
                        return output
                    visual_features = recomputed
            
            # CRITICAL: Check if visual features have NaN
            if torch.isnan(visual_features).any() or torch.isinf(visual_features).any():
                nan_count = torch.isnan(visual_features).sum().item()
                inf_count = torch.isinf(visual_features).sum().item()
                raise RuntimeError(
                    f"❌ FATAL: Visual features are NaN/Inf for LLM layer {layer_idx}!\n"
                    f"   NaN count: {nan_count}/{visual_features.numel()}\n"
                    f"   Inf count: {inf_count}/{visual_features.numel()}\n"
                    f"   Shape: {visual_features.shape}\n"
                    f"   This indicates DVP layer {layer_idx} produced NaN.\n"
                    f"   Check DVP gate values and layer {layer_idx} processing."
                )
            
            # Use the enhanced text-vision fusion
            enhanced_hidden_states = self.flamingo_processor.enhance_text_with_vision(
                text_embeddings=hidden_states,
                visual_features=visual_features
            )
            
            # CRITICAL: Check if gated attention produced NaN
            if torch.isnan(enhanced_hidden_states).any() or torch.isinf(enhanced_hidden_states).any():
                nan_count = torch.isnan(enhanced_hidden_states).sum().item()
                inf_count = torch.isinf(enhanced_hidden_states).sum().item()
                raise RuntimeError(
                    f"❌ FATAL: Gated attention produced NaN/Inf at layer {layer_idx}!\n"
                    f"   NaN count: {nan_count}/{enhanced_hidden_states.numel()}\n"
                    f"   Inf count: {inf_count}/{enhanced_hidden_states.numel()}\n"
                    f"   This indicates the GatedCrossAttentionBlock has issues.\n"
                    f"   Check flamingo_pytorch.GatedCrossAttentionBlock implementation."
                )
            
            # Only log once per layer set to avoid spam
            if layer_idx == min(self.gated_attention_layers) and not hasattr(self, '_gated_attention_logged'):
                if self._cached_num_images and any(count > 1 for count in self._cached_num_images):
                    sample_info = ", ".join([f"s{i}:{count}img" for i, count in enumerate(self._cached_num_images)])
                    # print(f"🎯 Enhanced gated attention active at layers {sorted(self.gated_attention_layers)}: [{sample_info}]")
                self._gated_attention_logged = True
            
            # Return enhanced output in the same format
            if isinstance(output, tuple):
                return (enhanced_hidden_states,) + output[1:]
            else:
                return enhanced_hidden_states
                
        except Exception as e:
            print(f"❌ Enhanced gated attention hook failed at layer {layer_idx}: {e}")
            # Return original output on error to avoid breaking the model
            return output

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[torch.LongTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_sizes_videos: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        vision_feature_layer: Optional[int] = None,
        vision_feature_select_strategy: Optional[str] = None,
        vision_aspect_ratio: Optional[str] = None,
        batch_num_images: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs
    ) -> Union[Tuple, LlavaOnevisionCausalLMOutputWithPast]:
        """
        Enhanced forward pass that works with current transformers version.
        
        This implementation:
        1. Preprocesses multimodal features with flamingo if enabled
        2. Calls super().forward() to use the parent's working implementation
        3. Uses hooks to inject gated attention at specified layers
        """
        
        # Clear cache at the beginning of each forward pass
        self._resampled_latents_cache = None
        self._cache_input_hash = None
        self._cached_multimodal_features = None
        self._cached_num_images = None
        self._visual_gated_outputs = {}  # Clear DVP cache
        self._projector_features_buffer = None
        self._projector_features_for_gating = None
        
        # Reset logging flags for this forward pass
        if hasattr(self, '_gated_attention_logged'):
            delattr(self, '_gated_attention_logged')
        if hasattr(self, '_visual_processing_logged'):
            delattr(self, '_visual_processing_logged')
        
        # Process multimodal features with flamingo if enabled and images are present
        if self._flamingo_processing_enabled and pixel_values is not None:
            try:
                # PROPER FLAMINGO APPROACH:
                # 1. Let the parent forward() extract actual multimodal projector features
                # 2. We'll hook into the multimodal projection stage later
                # 3. For now, we indicate that images are present for gated attention
                
                # Determine actual batch structure from available information
                
                # Method 1: If we have batch_num_images, sum it to get total images
                if batch_num_images is not None:
                    if len(batch_num_images.shape) == 0:  # scalar
                        total_images = batch_num_images.item() if batch_num_images.device.type != 'meta' else batch_num_images
                        batch_size = 1  # Single sample
                    elif len(batch_num_images.shape) == 1:  # vector
                        if len(batch_num_images) == 1:
                            # Single value - could be total images or images per sample
                            total_images = batch_num_images[0].item() if batch_num_images[0].device.type != 'meta' else batch_num_images[0]
                            # We need to determine if this is total or per-sample
                            if pixel_values.shape[0] == total_images:
                                # Likely: pixel_values is (total_images, C, H, W), batch_size = 1
                                batch_size = 1
                                images_per_sample = total_images
                            else:
                                # Try to derive batch_size from other info
                                batch_size = pixel_values.shape[0] // total_images if total_images > 0 else 1
                                images_per_sample = total_images
                        else:
                            # Multiple values - each is images per sample
                            batch_size = len(batch_num_images)
                            images_per_sample = batch_num_images.tolist()
                    else:
                        raise ValueError(f"Unexpected batch_num_images dimensions: {batch_num_images.shape}. Expected scalar or 1D tensor.")
                        
                # Method 2: Fallback to image_sizes analysis
                elif image_sizes is not None:
                    if len(image_sizes.shape) == 2:  # (num_images, 2) - height/width pairs
                        total_images = len(image_sizes)
                        if pixel_values.shape[0] == total_images:
                            batch_size = 1  # All images belong to one sample
                            images_per_sample = total_images
                        else:
                            # Equal distribution
                            if total_images % pixel_values.shape[0] != 0:
                                raise ValueError(f"Cannot distribute {total_images} images evenly across {pixel_values.shape[0]} pixel_values. Check data consistency.")
                            batch_size = pixel_values.shape[0] // total_images if total_images > 0 else 1
                            images_per_sample = total_images // batch_size if batch_size > 0 else 1
                    else:
                        raise ValueError(f"Unexpected image_sizes shape: {image_sizes.shape}. Expected 2D tensor with (num_images, 2).")
                        
                # Method 3: Last resort - infer from pixel_values only
                else:
                    batch_size = 1  # Single sample assumption
                    images_per_sample = pixel_values.shape[0]  # All images belong to this sample
                
                # Store the results
                if isinstance(images_per_sample, list):
                    self._cached_num_images = images_per_sample
                else:
                    self._cached_num_images = [images_per_sample] * batch_size
                
                # Only log once per training session to avoid spam
                if not hasattr(self, '_flamingo_logged'):
                    max_images = max(self._cached_num_images) if self._cached_num_images else 0
                    if max_images > 1:
                        print(f"🦩 Flamingo processing active with variable images: max={max_images}")
                    self._flamingo_logged = True
                
                self._images_present = True
                
            except Exception as e:
                print(f"❌ Flamingo preprocessing error: {e}")
                raise RuntimeError(f"Failed to process images for flamingo components: {e}") from e
        else:
            # No images present - gated attention will be skipped
            self._images_present = False
            self._cached_multimodal_features = None
            self._cached_num_images = None
        
        # Process visual features through enhanced transformer if images are present
        if self._flamingo_processing_enabled and self._images_present and pixel_values is not None:
            self._prepare_projector_features(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                vision_aspect_ratio=vision_aspect_ratio,
                batch_num_images=batch_num_images,
            )

            self._process_visual_features_for_gated_attention()
        
        # Call parent's forward method (this is guaranteed to work)
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            pixel_values_videos=pixel_values_videos,
            image_sizes_videos=image_sizes_videos,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            vision_aspect_ratio=vision_aspect_ratio,
            batch_num_images=batch_num_images,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            **kwargs
        )

    def _process_visual_features_for_gated_attention(self):
        """Run projector features through sampler perceiver and stage layer-aligned tensors."""
        try:
            if self._projector_features_for_gating is None:
                return

            batch_size = len(self._cached_num_images) if self._cached_num_images else 0
            if batch_size == 0:
                return

            # Lazy dtype initialization: Ensure perceiver has correct dtype on first use
            if not self._perceiver_dtype_initialized and hasattr(self.flamingo_processor, 'perceiver_resampler'):
                perceiver = self.flamingo_processor.perceiver_resampler
                if hasattr(perceiver, 'perceiver'):  # OfficialPerceiverAdapter
                    # Use target_dtype from flamingo_processor initialization
                    # This was set from the model's compute dtype (bf16=true in config)
                    target_dtype = self.flamingo_processor.target_dtype
                    perceiver_dtype = perceiver.perceiver.latents.dtype
                    
                    print(f"[INFO] 🔍 Dtype check - Target: {target_dtype}, Perceiver: {perceiver_dtype}")
                    
                    if perceiver_dtype != target_dtype:
                        print(f"[INFO] 🔧 Lazy dtype correction: perceiver {perceiver_dtype} -> {target_dtype}")
                        model_device = next(self.parameters()).device
                        if hasattr(perceiver, 'set_dtype_and_device'):
                            perceiver.set_dtype_and_device(target_dtype, model_device)
                        print(f"[INFO] ✅ Perceiver dtype corrected to {perceiver.perceiver.latents.dtype}")
                    else:
                        print(f"[INFO] ✅ Perceiver dtype already correct: {perceiver_dtype}")
                self._perceiver_dtype_initialized = True

            # Use perceiver dtype for consistency
            collated_features = self._projector_features_for_gating.to(
                self.flamingo_processor.perceiver_resampler.perceiver.latents.dtype
            )

            _, gated_layer_outputs = self.flamingo_processor.process_multimodal_features(
                concatenated_features=collated_features,
                num_images_per_sample=torch.tensor(self._cached_num_images) if self._cached_num_images else None,
                return_gated_layers=True
            )

            if gated_layer_outputs:
                self._visual_gated_outputs = gated_layer_outputs
                if not hasattr(self, '_visual_processing_logged'):
                    # print(f"🧠 DVP processed {len(gated_layer_outputs)} gated layers: {sorted(gated_layer_outputs.keys())}")
                    self._visual_processing_logged = True
            else:
                self._visual_gated_outputs = {}

        except Exception as e:
            print(f"❌ Visual feature processing failed: {e}")
            import traceback
            traceback.print_exc()
            # Fail fast - don't allow training to continue with broken visual processing
            raise RuntimeError(f"Visual feature processing failed: {e}") from e

    def _recompute_visual_features_for_layer(self, layer_idx: int, target_dtype: torch.dtype):
        """Re-run perceiver + DVP to obtain a fresh tensor for the requested layer."""
        if self._projector_features_for_gating is None or not self._cached_num_images:
            return None

        try:
            collated = self._projector_features_for_gating.to(
                self.flamingo_processor.perceiver_resampler.perceiver.latents.dtype
            )

            features, gated_layer_outputs = self.flamingo_processor.process_multimodal_features(
                concatenated_features=collated,
                num_images_per_sample=torch.tensor(self._cached_num_images, device=collated.device),
                return_gated_layers=True
            )

            if self.flamingo_processor.use_dvp and gated_layer_outputs:
                self._visual_gated_outputs = gated_layer_outputs
                if layer_idx not in self._visual_gated_outputs:
                    return None
                return self._visual_gated_outputs[layer_idx].to(target_dtype)

            # Perceiver-only path: use the resampled latents directly
            baseline = features.to(target_dtype)
            self._visual_gated_outputs = {layer_idx: baseline}
            return baseline

        except Exception as e:
            print(f"❌ Failed to recompute visual features for layer {layer_idx}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def enable_flamingo_processing(self, enable: bool = True):
        """Enable or disable flamingo processing."""
        self._flamingo_processing_enabled = enable
        if hasattr(self, 'flamingo_processor'):
            print(f"🎯 Flamingo processing {'enabled' if enable else 'disabled'}")
        
    def get_flamingo_config(self) -> Dict[str, Any]:
        """Get current flamingo configuration."""
        return self.flamingo_config.copy()
    
    def update_flamingo_config(self, **kwargs):
        """Update flamingo configuration."""
        for key, value in kwargs.items():
            if key in self.flamingo_config:
                self.flamingo_config[key] = value
                print(f"🔧 Updated flamingo config: {key} = {value}")
                
    def has_gated_attention_at_layer(self, layer_idx: int) -> bool:
        """Check if gated attention is enabled at a specific layer."""
        return layer_idx in self.gated_attention_layers

    @property
    def gated_attention_layers(self) -> set:
        """Get gated attention layers, ensuring attribute always exists."""
        if not hasattr(self, '_gated_attention_layers'):
            # Fallback for models loaded from old checkpoints
            self._gated_attention_layers = set([4, 8, 12, 16, 20, 24])
        return self._gated_attention_layers

    @gated_attention_layers.setter
    def gated_attention_layers(self, value: set):
        """Set gated attention layers."""
        self._gated_attention_layers = value
    
    def get_memory_usage(self):
        """
        Get memory usage statistics for the enhanced model.
        
        Returns:
            dict: Memory usage statistics including flamingo overhead
        """
        # Calculate base model parameters (parent class parameters)
        base_params = sum(p.numel() for p in super().parameters())
        
        # Calculate flamingo parameters if available
        flamingo_params = 0
        if hasattr(self, 'flamingo_processor') and self.flamingo_processor is not None:
            flamingo_params = sum(p.numel() for p in self.flamingo_processor.parameters())
        
        # Calculate total parameters
        total_params = base_params + flamingo_params
        
        # Calculate overhead percentage
        flamingo_overhead = (flamingo_params / base_params * 100) if base_params > 0 else 0.0
        
        return {
            'base_params': base_params,
            'flamingo_params': flamingo_params,
            'total_params': total_params,
            'flamingo_overhead': flamingo_overhead
        }
    
    def __del__(self):
        """Cleanup hooks when model is deleted."""
        for handle in getattr(self, '_hook_handles', []):
            handle.remove()


def create_enhanced_llava_onevision_model(
    model_name: str = "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    flamingo_config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> EnhancedLlavaOnevisionForConditionalGeneration:
    """
    Factory function to create enhanced LLaVA-OneVision model.
    
    Args:
        model_name: Model name or path
        flamingo_config: Optional flamingo configuration
        **kwargs: Additional arguments for model loading
        
    Returns:
        Enhanced model instance
    """
    from transformers import AutoConfig
    
    config = AutoConfig.from_pretrained(model_name)
    model = EnhancedLlavaOnevisionForConditionalGeneration.from_pretrained(
        model_name,
        config=config,
        flamingo_config=flamingo_config,
        **kwargs
    )

    # Reinitialize perceiver components after full model loading to prevent corruption
    if hasattr(model, '_flamingo_processing_enabled') and model._flamingo_processing_enabled:
        try:
            model._reinitialize_perceiver_components()
            model._reinitialize_dvp()
            model._reinitialize_gated_attention()
            print("✅ Flamingo components reinitialized successfully")
        except Exception as e:
            print(f"[ERROR] Flamingo reinitialization failed: {e}")
            import traceback
            traceback.print_exc()

    # Reinitialize salience head (VarDPP) independently of Flamingo
    # (salience head is controlled by loss config, not flamingo config)
    if hasattr(model, 'salience_head') and model.salience_head is not None:
        try:
            model._reinitialize_salience_head()
        except Exception as e:
            print(f"[ERROR] Salience head reinitialization failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Reinitialize decoder adapter (global alignment) independently of Flamingo
    # (decoder adapter is controlled by loss config, not flamingo config)
    if hasattr(model, 'decoder_adapter') and model.decoder_adapter is not None:
        try:
            model._reinitialize_decoder_adapter()
        except Exception as e:
            print(f"[ERROR] Decoder adapter reinitialization failed: {e}")
            import traceback
            traceback.print_exc()

    return model


def create_enhanced_model_from_config(
    config_path: str = "configs/image_text_config.json",
    device_map: str = "auto",
    torch_dtype=None,
    model_name_override: str = None,
    skip_reinitialization: bool = False
) -> EnhancedLlavaOnevisionForConditionalGeneration:
    """
    Create enhanced model using configuration file with proper device placement.
    
    Args:
        config_path: Path to configuration file
        device_map: Device placement strategy ("auto", "cuda", etc.)
        torch_dtype: Target dtype (defaults to torch.float16 for inference)
        model_name_override: Override model path (for checkpoint loading)
        
    Returns:
        Enhanced model instance configured from file and moved to appropriate device
    """
    import json
    
    # Default dtype for inference
    if torch_dtype is None:
        torch_dtype = torch.float16
    
    # Load configuration
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    if "flamingo" in config_data:
        config_data["flamingo"] = normalize_flamingo_config(config_data["flamingo"])
    
    # Use override if provided, otherwise use config
    if model_name_override:
        model_name = model_name_override
    else:
        model_name = config_data["model"]["model_name_or_path"]
    
    base_model_name = config_data["model"]["model_name_or_path"]
    
    # Extract loss configuration
    loss_config = config_data.get("loss", {"type": "causal_lm"})
    
    # Load model with enhanced capabilities and proper device placement
    print(f"🔧 Loading enhanced model with device_map='{device_map}' and dtype={torch_dtype}")
    
    # First load the base config (always from base model for compatibility)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(base_model_name)
    
    # CRITICAL FIX: Store config_path, target dtype, and loss_config in config
    # These will be used during __init__ when from_pretrained creates the model instance
    # Store as string to avoid JSON serialization issues
    config._config_path = config_path
    config._target_dtype_str = str(torch_dtype)
    config._loss_config = loss_config  # Pass loss config for salience head initialization
    
    # CORRECT APPROACH: Call from_pretrained directly on the class
    # This will:
    # 1. Create model instance using __init__ (which will initialize flamingo with correct dtype)
    # 2. Load pretrained weights
    # 3. Apply device_map and torch_dtype
    model = EnhancedLlavaOnevisionForConditionalGeneration.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch_dtype,
        device_map=device_map,
        low_cpu_mem_usage=True
    )

    # Re-initialize Flamingo components only when requested (typically for base model load)
    if not skip_reinitialization and hasattr(model, '_flamingo_processing_enabled') and model._flamingo_processing_enabled:
        try:
            model._reinitialize_perceiver_components()
            model._reinitialize_dvp()
            model._reinitialize_gated_attention()
            print("✅ Flamingo components reinitialized successfully")
        except Exception as e:
            print(f"[ERROR] Flamingo reinitialization failed: {e}")
            import traceback
            traceback.print_exc()
    elif skip_reinitialization:
        print("ℹ️  Skipping Flamingo component reinitialization to preserve checkpoint weights")

    # Reinitialize salience head (VarDPP) independently of Flamingo when not skipping
    if not skip_reinitialization and hasattr(model, 'salience_head') and model.salience_head is not None:
        try:
            model._reinitialize_salience_head()
        except Exception as e:
            print(f"[ERROR] Salience head reinitialization failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Reinitialize decoder adapter (global alignment) independently of Flamingo when not skipping
    if not skip_reinitialization and hasattr(model, 'decoder_adapter') and model.decoder_adapter is not None:
        try:
            model._reinitialize_decoder_adapter()
        except Exception as e:
            print(f"[ERROR] Decoder adapter reinitialization failed: {e}")
            import traceback
            traceback.print_exc()

    return model