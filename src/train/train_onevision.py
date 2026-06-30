import os
import sys
import torch
import argparse
import pandas as pd
import csv
from dataclasses import dataclass, field
import pathlib
from typing import Dict, Optional, Sequence, List
import logging
import json
import warnings

# Suppress batch_num_images warnings early
warnings.filterwarnings("ignore", message=".*batch_num_images.*")

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from transformers import (
    AutoProcessor, 
    LlavaOnevisionForConditionalGeneration,
    TrainingArguments,
    BitsAndBytesConfig
)
# Import enhanced model for automatic flamingo support
try:
    from src.enhanced_onevision_model import create_enhanced_model_from_config
    ENHANCED_MODEL_AVAILABLE = True
except ImportError:
    ENHANCED_MODEL_AVAILABLE = False
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, PeftModel
from src.config_utils import load_config
from src.train.onevision_dataset import make_onevision_data_module
from src.utils import get_attention_implementation, print_attention_info
from src.train.memory_efficient_trainer import MemoryEfficientTrainer
from src.train.multimodal_trainer import MultimodalSummarizationTrainer
from src.train.gradient_logging import GradientStatsLogger
import numpy as np
import gc

# Try to import custom loss (optional)
try:
    from src.loss.multimodal_loss import MultimodalSummarizationLoss
    MULTIMODAL_LOSS_AVAILABLE = True
except ImportError:
    MULTIMODAL_LOSS_AVAILABLE = False
    print("[WARNING] MultimodalSummarizationLoss not available. Using default loss.")

# Enable Flash Attention backend early
if torch.cuda.is_available():
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        print("Flash Attention backend enabled")
    except Exception as e:
        print(f"Failed to enable Flash Attention backend: {e}")

local_rank = None

# Default configuration path
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
                                   "configs", "image_text_config.json")

def rank0_print(*args):
    if local_rank == 0 or local_rank == -1:
        print(*args)

def _verify_custom_components_loaded(model, config, print_fn=print):
    """
    Verify which custom components were successfully loaded from checkpoint.
    
    Checks:
    - Flamingo components (perceiver, DVP, gated attention)
    - VarDPP components (salience head)
    - Global alignment components (decoder adapter)
    
    Args:
        model: The loaded model
        config: Full configuration dict
        print_fn: Print function to use (default: print, or rank0_print for distributed)
    """
    print_fn("\n" + "="*80)
    print_fn("🔍 CHECKPOINT COMPONENT VERIFICATION")
    print_fn("="*80)
    
    flamingo_config = config.get("flamingo", {})
    loss_config = config.get("loss", {})
    
    components_found = []
    components_missing = []
    
    # Handle PEFT wrapped models
    base_model = model.base_model.model if hasattr(model, 'base_model') and hasattr(model.base_model, 'model') else \
                 model.base_model if hasattr(model, 'base_model') else model
    
    # ========================================
    # 1. CHECK FLAMINGO COMPONENTS
    # ========================================
    _check_flamingo_components(base_model, flamingo_config, components_found, components_missing, print_fn)
    
    # ========================================
    # 2. CHECK VARDPP COMPONENTS (Image Selection)
    # ========================================
    vardpp_lambda = loss_config.get('lambda_vardpp', 0.0)
    vardpp_enabled = vardpp_lambda > 0 and loss_config.get('vardpp', {}).get('enable', True)
    
    if vardpp_enabled:
        if hasattr(base_model, 'salience_head') and base_model.salience_head is not None:
            # Check if salience head has reasonable weights (not just initialized)
            first_layer = None
            for module in base_model.salience_head.modules():
                if isinstance(module, torch.nn.Linear):
                    first_layer = module
                    break
            
            if first_layer is not None:
                weight_mean = first_layer.weight.abs().mean().item()
                weight_std = first_layer.weight.std().item()
                components_found.append(
                    f"✅ salience_head (VarDPP) "
                    f"(weight_mean={weight_mean:.6f}, weight_std={weight_std:.6f})"
                )
            else:
                components_missing.append("⚠️  salience_head (VarDPP) - no Linear layers found")
        else:
            components_missing.append("❌ salience_head (VarDPP) - NOT FOUND (but enabled in config!)")
    
    # ========================================
    # 3. CHECK GLOBAL ALIGNMENT COMPONENTS
    # ========================================
    global_lambda = loss_config.get('lambda_global', 0.0)
    global_config = loss_config.get('global_alignment', {})
    global_enabled = global_lambda > 0 and global_config.get('enable', True)
    
    if global_enabled:
        if hasattr(base_model, 'decoder_adapter') and base_model.decoder_adapter is not None:
            # Check decoder adapter projection weights
            if hasattr(base_model.decoder_adapter, 'projection'):
                first_layer = None
                for module in base_model.decoder_adapter.projection.modules():
                    if isinstance(module, torch.nn.Linear):
                        first_layer = module
                        break
                
                if first_layer is not None:
                    weight_mean = first_layer.weight.abs().mean().item()
                    weight_std = first_layer.weight.std().item()
                    components_found.append(
                        f"✅ decoder_adapter (L_global) "
                        f"(weight_mean={weight_mean:.6f}, weight_std={weight_std:.6f})"
                    )
                else:
                    components_missing.append("⚠️  decoder_adapter (L_global) - no Linear layers found")
            else:
                components_missing.append("⚠️  decoder_adapter (L_global) - no projection found")
        else:
            components_missing.append("❌ decoder_adapter (L_global) - NOT FOUND (but enabled in config!)")
    
    # Print results
    if components_found:
        print_fn("\n📦 Components restored from checkpoint:")
        for comp in components_found:
            print_fn(f"   {comp}")
    
    if components_missing:
        print_fn("\n⚠️  Components NOT restored (or have issues):")
        for comp in components_missing:
            print_fn(f"   {comp}")
    
    if not components_found and not components_missing:
        print_fn("ℹ️  No custom components expected (all disabled in config)")
    
    print_fn("="*80 + "\n")

def _check_flamingo_components(base_model, flamingo_config, components_found, components_missing, print_fn):
    """Helper to check Flamingo components specifically."""
    enable_flamingo = flamingo_config.get("enable_flamingo_processing", False)
    use_dvp = flamingo_config.get("use_dvp", False)
    
    # Check if model has flamingo components
    has_flamingo_processor = hasattr(base_model, 'flamingo_processor')
    
    if not has_flamingo_processor:
        if enable_flamingo:
            components_missing.append("❌ flamingo_processor - NOT FOUND (but enabled in config!)")
        return
    
    fp = base_model.flamingo_processor
    
    # 1. Check Perceiver Resampler
    if enable_flamingo and hasattr(fp, 'perceiver_resampler'):
        perceiver = fp.perceiver_resampler
        if hasattr(perceiver, 'perceiver') and hasattr(perceiver.perceiver, 'latents'):
            latents = perceiver.perceiver.latents
            # Check if latents have non-zero values (not freshly reinitialized)
            if latents.numel() > 0:
                latents_mean = latents.abs().mean().item()
                latents_std = latents.std().item()
                if latents_mean > 0.0001:  # Non-trivial values
                    components_found.append(
                        f"✅ flamingo_processor.perceiver_resampler.* "
                        f"(latents: {latents.shape}, mean={latents_mean:.6f}, std={latents_std:.6f})"
                    )
                else:
                    components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (values near zero)")
            else:
                components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (empty latents)")
        else:
            components_missing.append("⚠️  flamingo_processor.perceiver_resampler.* (incomplete structure)")
    elif enable_flamingo:
        components_missing.append("❌ flamingo_processor.perceiver_resampler.* (not found)")
    
    # 2. Check DVP stack
    gated_layers = flamingo_config.get("gated_attention_layers", [])
    if use_dvp and hasattr(fp, 'dvp') and fp.dvp is not None:
        dvp = fp.dvp
        if hasattr(dvp, 'layers') and len(dvp.layers) > 0:
            # Report stats for layers relevant to gated attention mechanism
            # Sample up to the number of gated layers, or all layers if fewer
            num_layers_to_sample = min(len(gated_layers), len(dvp.layers)) if gated_layers else min(3, len(dvp.layers))
            layer_indices = list(range(num_layers_to_sample))
            
            stats = []
            for idx in layer_indices:
                layer = dvp.layers[idx]
                if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'qkv_proj'):
                    weight = layer.self_attn.qkv_proj.weight
                    stats.append(
                        f"L{idx:02d}: mean={weight.mean().item():.2e}, std={weight.std().item():.2e}, "
                        f"abs_mean={weight.abs().mean().item():.2e}, max={weight.abs().max().item():.2e}"
                    )
            summary = " | ".join(stats) if stats else "weights unavailable"
            gated_info = f" (feeds gated_attention at decoder_layers={gated_layers})" if gated_layers else ""
            components_found.append(
                f"✅ flamingo_processor.dvp.* (layers={len(dvp.layers)}; {summary}{gated_info})"
            )
        else:
            components_missing.append("⚠️  flamingo_processor.dvp.* (no layers)")
    elif use_dvp:
        components_missing.append("❌ flamingo_processor.dvp.* (not found)")
    else:
        components_found.append("ℹ️  DVP disabled (perceiver-only mode)")
    
    # 3. Check Gated Attention
    if enable_flamingo and len(gated_layers) > 0 and hasattr(fp, 'gated_attention'):
        gated = fp.gated_attention
        if hasattr(gated, 'attn_gate') and hasattr(gated, 'ff_gate'):
            attn_gate = gated.attn_gate
            ff_gate = gated.ff_gate
            
            attn_gate_val = attn_gate.item() if attn_gate.numel() == 1 else attn_gate.mean().item()
            ff_gate_val = ff_gate.item() if ff_gate.numel() == 1 else ff_gate.mean().item()
            
            # Check attention weights
            if hasattr(gated, 'attn') and hasattr(gated.attn, 'to_q'):
                to_q_weight = gated.attn.to_q.weight
                weight_mean = to_q_weight.abs().mean().item()
                
                components_found.append(
                    f"✅ flamingo_processor.gated_attention.* "
                    f"(attn_gate={attn_gate_val:.6f}, ff_gate={ff_gate_val:.6f}, layers={gated_layers})"
                )
            else:
                components_missing.append("⚠️  flamingo_processor.gated_attention.* (incomplete attention structure)")
        else:
            components_missing.append("⚠️  flamingo_processor.gated_attention.* (gates not found)")
    elif enable_flamingo and len(gated_layers) > 0:
        components_missing.append("❌ flamingo_processor.gated_attention.* (not found)")
    
    # Print results
    if components_found:
        print_fn("\n📦 Components restored from checkpoint:")
        for comp in components_found:
            print_fn(f"   {comp}")
    
    if components_missing:
        print_fn("\n⚠️  Components NOT restored (or have issues):")
        for comp in components_missing:
            print_fn(f"   {comp}")
    
    if not components_found and not components_missing:
        print_fn("ℹ️  No Flamingo components expected (disabled in config)")
    
    print_fn("="*60 + "\n")

# def find_all_linear_names(model):
#     """Find all linear layer names for LoRA targeting."""
#     cls = torch.nn.Linear
#     lora_module_names = set()
#     multimodal_keywords = ['multi_modal_projector', 'vision_tower']
#     for name, module in model.named_modules():
#         if any(mm_keyword in name for mm_keyword in multimodal_keywords):
#             continue
#         if isinstance(module, cls):
#             lora_module_names.add(name)

#     if 'lm_head' in lora_module_names:  # needed for 16-bit
#         lora_module_names.remove('lm_head')
#     return list(lora_module_names)

def find_all_linear_names(
    model,
    include_mlp: bool = True,
    extra_allow: tuple = (),
    extra_block: tuple = ()
):
    """
    Collect Linear submodules to LoRA-ize, focusing on the LLM stack.
    - include_mlp: also include MLP {up_proj, down_proj, gate_proj}
    - extra_allow: iterable of substrings to additionally allow
    - extra_block: iterable of substrings to additionally block
    """
    import torch
    from torch import nn

    # ---- Allow/Block lists ----
    attn_allow = {"q_proj", "k_proj", "v_proj", "o_proj"}
    mlp_allow  = {"up_proj", "down_proj", "gate_proj"} if include_mlp else set()
    allow_set  = set(extra_allow) | attn_allow | mlp_allow

    # Skip anything clearly non-LLM or output/embeddings
    block_set = {
        "vision_tower",
        "multi_modal_projector",  # some repos
        "mm_projector",           # others use this name
        "flamingo_processor",     # flamingo components should be fully trainable, not LoRA
        "lm_head",
        "embed_tokens",
        "wte", "wpe"              # just in case of GPT-ish naming
    } | set(extra_block)

    lora_module_names = set()

    for name, module in model.named_modules():
        # Type filter: only Linear
        if not isinstance(module, nn.Linear):
            continue

        # Blocklist first
        if any(b in name for b in block_set):
            continue

        # Allowlist by substrings
        if any(a in name for a in allow_set):
            lora_module_names.add(name)

    # Final safety: remove lm_head if it slipped through
    lora_module_names.discard("lm_head")

    # Deterministic ordering helps with diffs/repro
    return sorted(lora_module_names)


def train_onevision_summarization(config_path=DEFAULT_CONFIG_PATH):
    """Train LLaVA-OneVision for image-text summarization."""
    global local_rank

    
    # Load configuration from file
    config = load_config(config_path)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    
    # Extract configuration sections
    model_config = config["model"]
    training_config = config["training"]
    data_config = config["data"]
    prompts_config = config.get("prompts", {})
    loss_config = config.get("loss", {"type": "causal_lm"})  # Default to standard loss
    
    # Add prompts config path to data config for dataset initialization
    if "config_path" in prompts_config:
        data_config["prompts_config_path"] = prompts_config["config_path"]
    
    rank0_print(f"Training LLaVA-OneVision: {model_config['model_name_or_path']}")
    rank0_print(f"Loss type: {loss_config.get('type', 'causal_lm')}")
    
    # Setup training arguments with dynamic Adafactor support
    # Note: Adafactor parameters are handled by transformers internally when optim="adafactor"
    # They should be in the config but not passed directly to TrainingArguments
    
    # Handle learning rate for Adafactor (can be None for automatic scaling)
    learning_rate = training_config.get("learning_rate")
    if learning_rate is None and training_config.get("optim") == "adafactor":
        # Set a dummy learning rate for TrainingArguments, Adafactor will override this
        learning_rate = 1.0  # Dummy value, will be ignored by Adafactor with relative_step=True
    elif learning_rate is None:
        learning_rate = 2e-5  # Default fallback for other optimizers
    
    # Handle gradient clipping
    max_grad_norm = training_config.get("max_grad_norm", 1.0)
    if training_config.get("optim") == "adafactor" and max_grad_norm is None:
        max_grad_norm = None  # Disable external clipping for Adafactor
    elif max_grad_norm is None:
        max_grad_norm = 1.0  # Default for other optimizers
    
    training_args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_train_epochs"],
        per_device_train_batch_size=training_config["per_device_train_batch_size"],
        per_device_eval_batch_size=training_config.get("per_device_eval_batch_size", 
                                                      training_config["per_device_train_batch_size"]),
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        learning_rate=learning_rate,
        optim=training_config.get("optim", "adamw_bnb_8bit"),  # Use config optimizer or default
        fp16=training_config["fp16"],
        bf16=training_config["bf16"],
        logging_steps=training_config.get("logging_steps", 10),
        logging_first_step=training_config.get("logging_first_step", False),
        # Evaluation and checkpoint saving settings
        eval_strategy=training_config.get("eval_strategy", "no"),
        eval_steps=training_config.get("eval_steps", None),
        save_strategy=training_config.get("save_strategy", "epoch"),
        save_steps=training_config.get("save_steps", None),
        save_total_limit=training_config.get("save_total_limit", 3),
        # Load best model at the end of training
        metric_for_best_model=training_config.get("metric_for_best_model", "eval_loss"),
        greater_is_better=training_config.get("greater_is_better", False),
        load_best_model_at_end=training_config.get("load_best_model_at_end", False),
        # Other settings
        report_to="tensorboard",
        remove_unused_columns=False,
        weight_decay=training_config.get("weight_decay", 0.0),
        # Memory optimization settings
        gradient_checkpointing=training_config.get("gradient_checkpointing", True),
        max_grad_norm=max_grad_norm,
        # DDP settings
        ddp_find_unused_parameters=False,
        # Data loading settings
        dataloader_num_workers=training_config["dataloader_num_workers"],
        dataloader_prefetch_factor=training_config["dataloader_prefetch_factor"],
        dataloader_pin_memory=training_config.get("dataloader_pin_memory", False),
        dataloader_persistent_workers=training_config["dataloader_persistent_workers"],
    )
    
    # Debug: Print optimizer configuration
    if training_config.get("optim") == "adafactor":
        rank0_print("=== Adafactor Optimizer Configuration ===")
        rank0_print(f"Optimizer: {training_args.optim}")
        rank0_print(f"Learning Rate: {learning_rate}")
        rank0_print(f"Scale Parameter: {training_config.get('adafactor_scale_parameter', 'Not set')}")
        rank0_print(f"Relative Step: {training_config.get('adafactor_relative_step', 'Not set')}")
        rank0_print(f"Warmup Init: {training_config.get('adafactor_warmup_init', 'Not set')}")
        rank0_print(f"Clip Threshold: {training_config.get('adafactor_clip_threshold', 'Not set')}")
        rank0_print(f"External Grad Clipping: {max_grad_norm}")
        rank0_print(f"Gradient Accumulation Steps: {training_args.gradient_accumulation_steps}")
        rank0_print("Note: Adafactor parameters are handled by transformers internally")
        rank0_print("==========================================")
    
    compute_dtype = (torch.float16 if training_args.fp16 else 
                     (torch.bfloat16 if training_args.bf16 else torch.float32))
    
    # Load processor
    rank0_print("Loading processor...")
    processor = AutoProcessor.from_pretrained(
        model_config["model_name_or_path"], 
        cache_dir=os.environ.get("TRANSFORMERS_CACHE"),
        use_fast=False
    )
    processor.tokenizer.padding_side = "left"
    
    # Set pad token if not already configured
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    
    # Memory cleanup after processor loading
    gc.collect()
    torch.cuda.empty_cache()

    # Model loading and configuration
    bnb_model_from_pretrained_args = {}
    bits = training_config.get("bits", 16)
    if bits in [4, 8]:
        bnb_model_from_pretrained_args.update(dict(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=bits == 4,
                load_in_8bit=bits == 8,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
        ))
    
    # Detect the best available attention implementation
    attn_implementation = get_attention_implementation(prefer_flash_attention=True)
    rank0_print(f"Detected attention implementation: {attn_implementation}")
    print_attention_info(attn_implementation)
    
    # Check if enhanced model should be used (for flamingo or custom loss)
    flamingo_config = config.get("flamingo", {})
    use_flamingo = flamingo_config.get("enable_flamingo_processing", False) and ENHANCED_MODEL_AVAILABLE
    
    # Check if custom multimodal loss is enabled (requires enhanced model for salience head, etc.)
    loss_type = loss_config.get('type', 'causal_lm')
    use_custom_loss = (loss_type == 'multimodal_summarization') and ENHANCED_MODEL_AVAILABLE
    
    # Use enhanced model if either flamingo or custom loss is enabled
    use_enhanced_model = (use_flamingo or use_custom_loss) and ENHANCED_MODEL_AVAILABLE
    preserve_flamingo_full_precision = False
    
    if use_enhanced_model:
        components = []
        if use_flamingo:
            components.append("Flamingo")
        if use_custom_loss:
            components.append(f"Custom Loss ({loss_type})")
        rank0_print(f"Loading Enhanced LLaVA-OneVision model ({', '.join(components)})...")
        if use_flamingo:
            rank0_print(f"Flamingo config - num_latents: {flamingo_config.get('num_latents', 64)}, max_images: {flamingo_config.get('max_images', data_config.get('max_images', 5))}")
        # Use enhanced model with config file - NO FALLBACK, fail fast if requested
        # Note: create_enhanced_model_from_config will load loss_config from config file
        model = create_enhanced_model_from_config(
            config_path=config_path,
            device_map=None,
            torch_dtype=compute_dtype,
            model_name_override=model_config["model_name_or_path"],
        )
        
        # Initialize salience head if not already done (backward compatibility)
        if not hasattr(model, 'salience_head') and hasattr(model, '_init_salience_head'):
            model._init_salience_head(loss_config)
        
        rank0_print("✅ Enhanced model loaded successfully")
        preserve_flamingo_full_precision = True
    
    if not use_enhanced_model:
        # Load standard model
        rank0_print("Loading standard LLaVA-OneVision model...")
        model_load_kwargs = {
            "torch_dtype": compute_dtype,
            "low_cpu_mem_usage": True,
        }
        model_load_kwargs.update(bnb_model_from_pretrained_args)
        
        # Add attention implementation if not eager
        if attn_implementation and attn_implementation != "eager":
            model_load_kwargs["attn_implementation"] = attn_implementation
            rank0_print(f"Loading model with {attn_implementation} attention")
        
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_config["model_name_or_path"],
            **model_load_kwargs
        )
    model.config.use_cache = False
    
    # Validate that requested components were successfully initialized
    if use_flamingo and hasattr(model, '_flamingo_processing_enabled') and model._flamingo_processing_enabled:
        pass  # Flamingo integration successful - details will be shown in component status report
    elif flamingo_config.get("enable_flamingo_processing", False):
        # Flamingo processing was explicitly requested but failed - raise error instead of silent fallback
        error_msg = (
            "❌ FLAMINGO PROCESSING REQUESTED BUT FAILED TO INITIALIZE!\n"
            f"   - Flamingo enabled in config: {flamingo_config.get('enable_flamingo_processing', False)}\n"
            f"   - Enhanced model available: {ENHANCED_MODEL_AVAILABLE}\n"
            f"   - Model has _flamingo_processing_enabled: {hasattr(model, '_flamingo_processing_enabled')}\n"
        )
        if hasattr(model, '_flamingo_processing_enabled'):
            error_msg += f"   - _flamingo_processing_enabled value: {model._flamingo_processing_enabled}\n"
        error_msg += (
            "\nPlease check:\n"
            "1. Enhanced model import is working\n" 
            "2. Flamingo components are properly initialized\n"
            "3. No exceptions during model creation\n"
            "\nSet 'enable_flamingo_processing': false in config to use standard LLaVA-OneVision"
        )
        raise RuntimeError(error_msg)
    
    # Validate custom loss components if requested
    if use_custom_loss:
        # Check if salience head is required and initialized (for VarDPP component)
        vardpp_config = loss_config.get('vardpp', {})
        vardpp_lambda = loss_config.get('lambda_vardpp', 0.0)
        if vardpp_lambda > 0 and vardpp_config.get('enable', True):
            if not hasattr(model, 'salience_head'):
                error_msg = (
                    "❌ CUSTOM LOSS WITH VARDPP REQUESTED BUT SALIENCE HEAD NOT INITIALIZED!\n"
                    f"   - Loss type: {loss_type}\n"
                    f"   - lambda_vardpp: {vardpp_lambda}\n"
                    f"   - Enhanced model available: {ENHANCED_MODEL_AVAILABLE}\n"
                    f"   - Model has salience_head: {hasattr(model, 'salience_head')}\n"
                    "\nPlease check:\n"
                    "1. Enhanced model import is working\n"
                    "2. Loss config is being passed correctly to model initialization\n"
                    "3. lambda_vardpp > 0 in config\n"
                )
                raise RuntimeError(error_msg)
    
    # Verify attention implementation
    if attn_implementation and hasattr(model.config, "attn_implementation"):
        if model.config.attn_implementation == attn_implementation:
            rank0_print(f"Successfully enabled {attn_implementation} for faster training and reduced memory usage")
        else:
            rank0_print(f"Warning: Attempted to use {attn_implementation} but model is using {model.config.attn_implementation}")
    
    # Prepare model for k-bit training if needed
    if bits in [4, 8]:
        model.config.torch_dtype = compute_dtype
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing)

        if preserve_flamingo_full_precision and hasattr(model, 'flamingo_processor'):
            with torch.no_grad():
                for param in model.flamingo_processor.parameters():
                    param.data = param.data.to(compute_dtype)
                for buffer in model.flamingo_processor.buffers():
                    buffer.data = buffer.data.to(compute_dtype)

        # CRITICAL FIX: prepare_model_for_kbit_training converts trainable params to float32
        # We need to explicitly convert flamingo components back to compute_dtype (bfloat16)
        if use_flamingo and hasattr(model, 'flamingo_processor'):
            rank0_print(f"[INFO] 🔧 Re-converting flamingo components to {compute_dtype} after kbit preparation")
            model.flamingo_processor = model.flamingo_processor.to(compute_dtype)
            rank0_print(f"[INFO] ✅ Flamingo components converted to {compute_dtype}")

            mismatched = []
            for name, param in model.flamingo_processor.named_parameters():
                if param.dtype != compute_dtype:
                    mismatched.append((name, param.dtype))
            if mismatched:
                rank0_print("[WARNING] Flamingo component dtypes do not match compute dtype after conversion:")
                for name, dtype in mismatched[:10]:
                    rank0_print(f"    - {name}: {dtype}")
                if len(mismatched) > 10:
                    rank0_print(f"    ... {len(mismatched) - 10} more parameters")
                rank0_print("[WARNING] Consider disabling 4-bit quantization for flamingo components or adjust casting logic.")
        
        # Convert salience head (VarDPP) independently of Flamingo
        # (salience head is controlled by loss config, not flamingo config)
        if hasattr(model, 'salience_head') and model.salience_head is not None:
            rank0_print(f"[INFO] 🔧 Re-converting salience head to {compute_dtype} after kbit preparation")
            model.salience_head = model.salience_head.to(compute_dtype)
            rank0_print(f"[INFO] ✅ Salience head converted to {compute_dtype}")
        
        # Convert decoder adapter (global alignment) independently
        # (decoder adapter is controlled by loss config, not flamingo config)
        if hasattr(model, 'decoder_adapter') and model.decoder_adapter is not None:
            rank0_print(f"[INFO] 🔧 Re-converting decoder adapter to {compute_dtype} after kbit preparation")
            model.decoder_adapter = model.decoder_adapter.to(compute_dtype)
            rank0_print(f"[INFO] ✅ Decoder adapter converted to {compute_dtype}")
    
    # Ensure flamingo components are trainable (not frozen)
    if use_flamingo and hasattr(model, 'flamingo_processor'):
        for name, param in model.named_parameters():
            if 'flamingo_processor' in name:
                param.requires_grad = True
    
    # Ensure salience_head and decoder_adapter are trainable
    for name, param in model.named_parameters():
        if 'salience_head' in name:
            param.requires_grad = True
        if 'decoder_adapter' in name:
            param.requires_grad = True
    
    # Memory cleanup after model preparation
    gc.collect()
    torch.cuda.empty_cache()
    
    # Enable gradient checkpointing for memory efficiency
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    # Helper function to find checkpoint in output_dir
    def find_checkpoint(output_dir, resume_config):
        """Find checkpoint based on resume configuration."""
        if resume_config == "none":
            return None
        
        if not os.path.exists(output_dir):
            return None
        
        if resume_config == "auto":
            # Find latest checkpoint automatically
            checkpoints = [d for d in os.listdir(output_dir) 
                          if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))]
            if checkpoints:
                # Sort by checkpoint number
                checkpoints.sort(key=lambda x: int(x.split("-")[1]))
                latest = checkpoints[-1]
                return os.path.join(output_dir, latest)
            return None
        
        # Specific checkpoint name provided (e.g., "checkpoint-50")
        checkpoint_path = os.path.join(output_dir, resume_config) if not os.path.isabs(resume_config) else resume_config
        if os.path.isdir(checkpoint_path):
            return checkpoint_path
        
        rank0_print(f"⚠️  Checkpoint '{resume_config}' not found in {output_dir}")
        return None
    
    # Configure LoRA if enabled
    lora_enable = training_config.get("lora_enable", False)
    resume_config = training_config.get("resume_from_checkpoint", "auto")
    checkpoint_path = find_checkpoint(training_args.output_dir, resume_config)
    
    adapter_config_path = None
    has_lora_checkpoint = False
    if checkpoint_path:
        adapter_config_candidates = [
            os.path.join(checkpoint_path, "adapter_config.json"),
            os.path.join(checkpoint_path, "default", "adapter_config.json"),
        ]
        for candidate in adapter_config_candidates:
            if os.path.exists(candidate):
                adapter_config_path = candidate
                has_lora_checkpoint = True
                break

    # Convert model precision before LoRA setup
    if bits == 16:
        if training_args.bf16:
            model.to(torch.bfloat16)
        if training_args.fp16:
            model.to(torch.float16)

    if has_lora_checkpoint:
        if not lora_enable:
            rank0_print("⚠️  LoRA checkpoint found but lora_enable is False; enabling LoRA for resumed training")
        rank0_print(f"🔄 Resuming training from LoRA checkpoint: {checkpoint_path}")
        model = PeftModel.from_pretrained(
            model,
            checkpoint_path,
            is_trainable=True,
        )
        model = model.train()
        
        # Verify which custom components were restored from checkpoint
        _verify_custom_components_loaded(model, config, rank0_print)
        
        # Ensure flamingo components remain trainable
        if use_flamingo and hasattr(model, 'flamingo_processor'):
            for name, param in model.named_parameters():
                if 'flamingo_processor' in name:
                    param.requires_grad = True
        
        # Ensure salience_head and decoder_adapter remain trainable after checkpoint resume
        for name, param in model.named_parameters():
            if 'salience_head' in name:
                param.requires_grad = True
            if 'decoder_adapter' in name:
                param.requires_grad = True
    elif checkpoint_path:
        rank0_print(f"ℹ️  Found checkpoint at {checkpoint_path} but no LoRA adapter detected")
        rank0_print(f"ℹ️  Starting fresh training (checkpoint will only be used if Trainer's resume_from_checkpoint is set)")
    elif lora_enable:
        modules_to_save = []
        if use_flamingo and hasattr(model, "flamingo_processor"):
            modules_to_save.append("flamingo_processor")
            rank0_print("⚙️  Flamingo modules will be saved with LoRA checkpoint")
        
        # Save VarDPP components (image selection) with checkpoint
        if hasattr(model, "salience_head") and model.salience_head is not None:
            modules_to_save.append("salience_head")
            rank0_print("⚙️  Salience head (VarDPP) will be saved with LoRA checkpoint")
        
        # Save global alignment components (image-text alignment) with checkpoint
        if hasattr(model, "decoder_adapter") and model.decoder_adapter is not None:
            modules_to_save.append("decoder_adapter")
            rank0_print("⚙️  Decoder adapter (global alignment) will be saved with LoRA checkpoint")

        lora_config = LoraConfig(
            r=training_config.get("lora_r", 64),
            lora_alpha=training_config.get("lora_alpha", 16),
            target_modules=find_all_linear_names(model),
            lora_dropout=training_config.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            modules_to_save=modules_to_save or None,
        )

        # Apply LoRA adapters
        model = get_peft_model(model, lora_config)

        # Ensure flamingo components remain trainable and in correct dtype after LoRA setup
        if use_flamingo:
            # Access flamingo_processor through PEFT wrapper
            if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
                base_model = model.base_model.model
                if hasattr(base_model, 'flamingo_processor'):
                    rank0_print(f"[INFO] 🔧 Re-converting flamingo components to {compute_dtype} after LoRA wrapping")
                    base_model.flamingo_processor = base_model.flamingo_processor.to(compute_dtype)
                    rank0_print(f"[INFO] ✅ Flamingo components converted to {compute_dtype}")

                    mismatched = []
                    for name, param in base_model.flamingo_processor.named_parameters():
                        if param.dtype != compute_dtype:
                            mismatched.append((name, param.dtype))
                    if mismatched:
                        rank0_print("[WARNING] Flamingo component dtypes do not match compute dtype after LoRA wrapping:")
                        for name, dtype in mismatched[:10]:
                            rank0_print(f"    - {name}: {dtype}")
                        if len(mismatched) > 10:
                            rank0_print(f"    ... {len(mismatched) - 10} more parameters")
                        rank0_print("[WARNING] Consider disabling 4-bit quantization for flamingo components or adjust casting logic.")
        
        # Convert salience head (VarDPP) independently of Flamingo after LoRA wrapping
        # (salience head is controlled by loss config, not flamingo config)
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
            base_model = model.base_model.model
            if hasattr(base_model, 'salience_head') and base_model.salience_head is not None:
                rank0_print(f"[INFO] 🔧 Re-converting salience head to {compute_dtype} after LoRA wrapping")
                base_model.salience_head = base_model.salience_head.to(compute_dtype)
                rank0_print(f"[INFO] ✅ Salience head converted to {compute_dtype}")
            
            # Convert decoder adapter (global alignment) independently after LoRA wrapping
            # (decoder adapter is controlled by loss config, not flamingo config)
            if hasattr(base_model, 'decoder_adapter') and base_model.decoder_adapter is not None:
                rank0_print(f"[INFO] 🔧 Re-converting decoder adapter to {compute_dtype} after LoRA wrapping")
                base_model.decoder_adapter = base_model.decoder_adapter.to(compute_dtype)
                rank0_print(f"[INFO] ✅ Decoder adapter converted to {compute_dtype}")
            
            # Ensure requires_grad is True for all custom trainable components
            for name, param in model.named_parameters():
                if 'flamingo_processor' in name:
                    param.requires_grad = True
                # Also ensure salience_head and decoder_adapter are trainable
                if 'salience_head' in name:
                    param.requires_grad = True
                if 'decoder_adapter' in name:
                    param.requires_grad = True
    else:
        rank0_print("ℹ️  LoRA is disabled; training will update the full model parameters")
    
    # Print detailed component status before training
    from src.component_status_printer import print_component_status
    flamingo_config = config.get("flamingo", {})
    print_component_status(model, flamingo_config, rank0_print)
    
    # Prepare datasets
    rank0_print("Loading datasets...")
    data_module = make_onevision_data_module(processor=processor, data_config=data_config)
    
    # Prepare Adafactor config if using Adafactor
    adafactor_config = {}
    if training_config.get("optim") == "adafactor":
        adafactor_config = {
            'adafactor_scale_parameter': training_config.get('adafactor_scale_parameter', True),
            'adafactor_relative_step': training_config.get('adafactor_relative_step', True),
            'adafactor_warmup_init': training_config.get('adafactor_warmup_init', True),
            'adafactor_clip_threshold': training_config.get('adafactor_clip_threshold', 1.0),
        }
        rank0_print("Adafactor config prepared for trainer:", adafactor_config)
    
    # Import and define callbacks
    from transformers.trainer_callback import TrainerCallback
    
    class CUDACacheCleanupCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 100 == 0:  # Clear cache every 100 steps
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    class AdafactorDebugCallback(TrainerCallback):
        """Debug callback to monitor Adafactor optimizer behavior"""

        def __init__(self):
            self.step_count = 0
            self.nan_detected = False

        def on_step_begin(self, args, state, control, model=None, **kwargs):
            self.step_count += 1

            # Check for NaN in model parameters every 50 steps
            if self.step_count % 50 == 0:
                total_params = 0
                nan_params = 0

                for name, param in model.named_parameters():
                    if param.grad is not None:
                        total_params += param.numel()
                        if torch.isnan(param.grad).any():
                            nan_params += torch.isnan(param.grad).sum().item()

                if nan_params > 0:
                    print(f"[ERROR] NaN gradients detected at step {self.step_count}: {nan_params}/{total_params} parameters")
                    self.nan_detected = True

        def on_step_end(self, args, state, control, model=None, **kwargs):
            # Monitor learning rate changes for Adafactor
            if hasattr(model, 'optimizer') and model.optimizer is not None:
                if hasattr(model.optimizer, 'param_groups'):
                    for i, group in enumerate(model.optimizer.param_groups):
                        if 'lr' in group:
                            lr = group['lr']
                            if self.step_count % 100 == 0:  # Log every 100 steps
                                print(f"[DEBUG] Optimizer group {i} LR at step {self.step_count}: {lr:.2e}")

                                # Check for extreme learning rates that might cause instability
                                if lr > 1e-2 or lr < 1e-8:
                                    print(f"[WARNING] Extreme LR detected: {lr:.2e}")
    
    class LossTrackingCallback(TrainerCallback):
        """Custom callback to track and save training and validation losses."""
        
        def __init__(self, output_dir):
            self.output_dir = output_dir
            self.loss_file = os.path.join(output_dir, "loss_history.csv")
            self.losses = []
            
            # If we're resuming training, load existing loss history
            if os.path.exists(self.loss_file):
                try:
                    self.losses = pd.read_csv(self.loss_file).to_dict('records')
                    rank0_print(f"Loaded existing loss history from {self.loss_file} with {len(self.losses)} records")
                except Exception as e:
                    rank0_print(f"Warning: Could not load existing loss file: {e}")
                    self.losses = []
        
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            """Record validation metrics whenever evaluation happens"""
            if metrics:
                # Extract current epoch, may be fractional
                current_epoch = state.epoch
                
                # Get evaluation loss
                eval_loss = metrics.get("eval_loss", None)
                
                if eval_loss is not None:
                    # Check if we already have a record for this epoch
                    existing_entry = next((item for item in self.losses if item.get("epoch") == current_epoch), None)
                    
                    if existing_entry:
                        # Update existing entry
                        existing_entry["eval_loss"] = eval_loss
                    else:
                        # Create new entry with eval_loss
                        self.losses.append({
                            "epoch": current_epoch,
                            "step": state.global_step,
                            "eval_loss": eval_loss,
                            "train_loss": None  # Will be filled when training loss is reported
                        })
                    
                    # Save updated losses
                    self._save_losses()
        
        def on_log(self, args, state, control, logs=None, **kwargs):
            """Track training loss from logs, including individual components"""
            if logs and "loss" in logs and "epoch" in logs:
                current_epoch = logs["epoch"]
                train_loss = logs["loss"]
                
                # Extract loss components if available from state
                loss_components = {}
                if hasattr(state, 'last_loss_components'):
                    # Get individual loss components
                    components = state.last_loss_components
                    # Extract only main loss components for CSV
                    # Detailed sub-components are logged to console for monitoring
                    loss_components = {
                        "loss_ar": components.get("loss_ar"),
                        "loss_global": components.get("loss_global"),
                        "loss_vardpp": components.get("loss_vardpp"),
                        # Fix 6: Include EMA values for smooth trend monitoring
                        "loss_ar_ema": components.get("loss_ar_ema"),
                        "loss_vardpp_ema": components.get("loss_vardpp_ema"),
                        "loss_global_ema": components.get("loss_global_ema"),
                    }
                    # Remove None values
                    loss_components = {k: v for k, v in loss_components.items() if v is not None}
                
                # Also check logs for additional metrics (including global sub-components)
                for key in ["loss_ar", "loss_global", "loss_vardpp", "loss_vardpp_bce", "loss_vardpp_cardinality",
                           "loss_global_pos", "loss_global_neg_img", "loss_global_neg_text", "global_temperature"]:
                    if key in logs and key not in loss_components:
                        loss_components[key] = logs[key]
                
                # Print detailed loss breakdown (every 10 steps or at specified logging_steps)
                if state.global_step % args.logging_steps == 0 and loss_components:
                    rank0_print(f"\n📊 Loss Breakdown [Step {state.global_step}, Epoch {current_epoch:.2f}]:")
                    rank0_print(f"   Total Loss: {train_loss:.4f}")
                    if "loss_ar" in loss_components:
                        ema_str = ""
                        if "loss_ar_ema" in loss_components and loss_components["loss_ar_ema"] is not None:
                            ema_str = f" (EMA: {loss_components['loss_ar_ema']:.4f})"
                        rank0_print(f"   ├─ L_AR (Autoregressive): {loss_components['loss_ar']:.4f}{ema_str}")
                    if "loss_global" in loss_components:
                        ema_str = ""
                        if "loss_global_ema" in loss_components and loss_components["loss_global_ema"] is not None:
                            ema_str = f" (EMA: {loss_components['loss_global_ema']:.4f})"
                        rank0_print(f"   ├─ L_global (Image-Text Alignment): {loss_components['loss_global']:.4f}{ema_str}")
                        if "loss_global_pos" in loss_components:
                            rank0_print(f"   │  ├─ Positive: {loss_components['loss_global_pos']:.4f}")
                        if "loss_global_neg_img" in loss_components:
                            rank0_print(f"   │  ├─ Neg (Text-Image): {loss_components['loss_global_neg_img']:.4f}")
                        if "loss_global_neg_text" in loss_components:
                            rank0_print(f"   │  └─ Neg (Image-Text): {loss_components['loss_global_neg_text']:.4f}")
                        if "global_temperature" in loss_components:
                            rank0_print(f"   │  Temperature: {loss_components['global_temperature']:.4f}")
                    if "loss_vardpp" in loss_components:
                        ema_str = ""
                        if "loss_vardpp_ema" in loss_components and loss_components["loss_vardpp_ema"] is not None:
                            ema_str = f" (EMA: {loss_components['loss_vardpp_ema']:.4f})"
                        rank0_print(f"   └─ L_VarDPP (Image Selection): {loss_components['loss_vardpp']:.4f}{ema_str}")
                        if "loss_vardpp_bce" in loss_components:
                            rank0_print(f"      ├─ BCE: {loss_components['loss_vardpp_bce']:.4f}")
                        if "loss_vardpp_cardinality" in loss_components:
                            rank0_print(f"      └─ Cardinality: {loss_components['loss_vardpp_cardinality']:.4f}")
                        if "vardpp_predicted_mu" in loss_components and "vardpp_target_mu" in loss_components:
                            pred_mu = loss_components['vardpp_predicted_mu']
                            tgt_mu = loss_components['vardpp_target_mu']
                            rank0_print(f"   Image Count: {pred_mu:.2f} (target: {tgt_mu:.2f})")
                
                # Check if we already have a record for this epoch 
                existing_entry = next((item for item in self.losses if item.get("epoch") == current_epoch), None)
                
                if existing_entry:
                    # Update existing entry with train loss and components
                    existing_entry["train_loss"] = train_loss
                    existing_entry.update(loss_components)
                else:
                    # Create new entry with train_loss and components
                    entry = {
                        "epoch": current_epoch, 
                        "step": state.global_step,
                        "train_loss": train_loss,
                        "eval_loss": None,  # Will be filled when evaluation happens
                    }
                    entry.update(loss_components)
                    self.losses.append(entry)
                
                # Save updated losses
                self._save_losses()
        
        def _save_losses(self):
            """Save losses to CSV file"""
            if not self.losses:
                return
                
            # Convert to DataFrame and save
            df = pd.DataFrame(self.losses)
            
            # Ensure consistent column order
            # Basic columns first
            base_columns = ["epoch", "step", "train_loss", "eval_loss"]
            # Loss component columns (simplified for CSV readability)
            # Only track main components; detailed metrics available in console logs
            # Fix 6: Include EMA columns for smooth trend analysis
            component_columns = [
                "loss_ar",          # Autoregressive language modeling loss
                "loss_ar_ema",      # EMA of AR loss for trend monitoring
                "loss_vardpp",      # Total VarDPP image selection loss
                "loss_vardpp_ema",  # EMA of VarDPP loss for trend monitoring
                "loss_global",      # Global alignment loss
                "loss_global_ema",  # EMA of global loss for trend monitoring
            ]
            
            # Only include columns that exist in the data
            available_columns = [col for col in base_columns if col in df.columns]
            available_components = [col for col in component_columns if col in df.columns]
            
            # Reorder columns
            ordered_columns = available_columns + available_components
            
            # Add any remaining columns not in our predefined list
            remaining_columns = [col for col in df.columns if col not in ordered_columns]
            ordered_columns.extend(remaining_columns)
            
            df = df[ordered_columns]
            
            # Ensure the output directory exists
            os.makedirs(os.path.dirname(self.loss_file), exist_ok=True)
            
            # Format floats to 4 decimal places for readability
            for col in df.columns:
                if col not in ['epoch', 'step'] and df[col].dtype in ['float64', 'float32']:
                    df[col] = df[col].round(4)
            
            # Save to CSV
            df.to_csv(self.loss_file, index=False, float_format='%.4f')
            rank0_print(f"Loss history updated at {self.loss_file}")
    
    # Set up callbacks
    callbacks = [
        CUDACacheCleanupCallback(),
        AdafactorDebugCallback(),
        LossTrackingCallback(training_args.output_dir)
    ]
    
    # Create memory-efficient trainer
    gradient_log_dir = os.path.join(training_args.output_dir, "gradient_stats")
    gradient_logger = GradientStatsLogger(
        output_dir=gradient_log_dir,
        log_every_n_steps=1,
    )
    
    # Initialize custom loss if enabled
    multimodal_loss = None
    use_custom_loss = (
        loss_config.get('type') == 'multimodal_summarization' and 
        MULTIMODAL_LOSS_AVAILABLE and
        loss_config.get('lambda_vardpp', 0.0) > 0
    )
    
    if use_custom_loss:
        rank0_print("Initializing MultimodalSummarizationLoss...")
        try:
            vardpp_config = loss_config.get('vardpp', {})
            global_config = loss_config.get('global_alignment', {})
            multimodal_loss = MultimodalSummarizationLoss(
                lambda_ar=loss_config.get('lambda_ar', 1.0),
                lambda_global=loss_config.get('lambda_global', 0.0),
                lambda_vardpp=loss_config.get('lambda_vardpp', 0.1),
                global_config=global_config,
                vardpp_config=vardpp_config,
                siglip_model=vardpp_config.get('siglip_model', 'google/siglip-so400m-patch14-384'),
                device='cuda' if torch.cuda.is_available() else 'cpu',
                dtype=compute_dtype,
                use_reference_summary=vardpp_config.get('use_reference_summary', True),
            )
            rank0_print("✅ MultimodalSummarizationLoss initialized successfully")
        except Exception as e:
            rank0_print(f"⚠️ Failed to initialize custom loss: {e}")
            rank0_print("   Falling back to default loss")
            multimodal_loss = None
    
    # Select trainer class based on whether custom loss is used
    if multimodal_loss is not None:
        rank0_print("Using MultimodalSummarizationTrainer with VarDPP loss")
        trainer = MultimodalSummarizationTrainer(
            model=model,
            processing_class=processor,
            args=training_args,
            callbacks=callbacks,
            adafactor_config=adafactor_config,
            gradient_logger=gradient_logger,
            multimodal_loss=multimodal_loss,
            vardpp_config=loss_config.get('vardpp', {}),
            **data_module
        )
    else:
        rank0_print("Using MemoryEfficientTrainer with default CausalLM loss")
        trainer = MemoryEfficientTrainer(
            model=model,
            processing_class=processor,
            args=training_args,
            callbacks=callbacks,
            adafactor_config=adafactor_config,
            gradient_logger=gradient_logger,
            **data_module
        )
    
    # Check for resume from checkpoint
    checkpoint_dirs = list(pathlib.Path(training_args.output_dir).glob("checkpoint-*"))
    if checkpoint_dirs:
        # Get the latest checkpoint to determine step count for global alignment warmup
        latest_checkpoint = max(checkpoint_dirs, key=lambda x: int(x.name.split('-')[-1]))
        resume_step = int(latest_checkpoint.name.split('-')[-1])
        
        # Restore global alignment step count to prevent warmup restart
        if multimodal_loss is not None and hasattr(multimodal_loss, 'set_global_step_count'):
            multimodal_loss.set_global_step_count(resume_step)
            rank0_print(f"✅ Restored global alignment step count to {resume_step}")
        
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    
    # Save model state
    trainer.save_state()
    model.config.use_cache = True
    
    # Save the final model
    rank0_print(f"Saving model to {training_args.output_dir}")
    trainer.save_model()
    processor.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LLaVA-OneVision for image-text summarization using a config file")
    parser.add_argument("--config", type=str, help="Path to the configuration file", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    
    train_onevision_summarization(args.config)
