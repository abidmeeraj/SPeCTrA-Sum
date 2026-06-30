#!/usr/bin/env python3
"""
Component Status Printer for SPeCTrA-Sum Training
This module provides functions to print detailed status of model components including:
- SigLIP (Vision Encoder) - should be frozen
- Multimodal Projector - should be frozen  
- LLM (Language Model) - should be fine-tuned with LoRA
- Flamingo Sampler Perceiver - trainable (config-dependent)
- Gated Attention Mechanism - trainable (config-dependent)
- Vision Transformer Stack - trainable (config-dependent)
"""

import torch
from typing import Dict, List, Tuple, Any, Optional
import logging

def count_parameters(module: torch.nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in a module.
    
    Args:
        module: PyTorch module to analyze
        
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in module.parameters())
    trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total_params, trainable_params

def format_parameter_count(count: int) -> str:
    """Format parameter count in a human readable way."""
    if count >= 1e9:
        return f"{count / 1e9:.2f}B"
    elif count >= 1e6:
        return f"{count / 1e6:.2f}M"
    elif count >= 1e3:
        return f"{count / 1e3:.2f}K"
    else:
        return str(count)

def get_component_status(model, flamingo_config: Optional[Dict] = None) -> Dict[str, Dict[str, Any]]:
    """
    Analyze model components and return their training status.
    
    Args:
        model: The loaded model (standard or enhanced)
        flamingo_config: Flamingo configuration if available
        
    Returns:
        Dictionary with component information
    """
    status = {}
    
    # 1. SigLIP Vision Encoder (should be frozen)
    if hasattr(model, 'vision_tower'):
        vision_tower = model.vision_tower
        total_params, trainable_params = count_parameters(vision_tower)
        status['siglip_vision_encoder'] = {
            'name': 'SigLIP Vision Encoder',
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen': trainable_params == 0,
            'expected_frozen': True,
            'percentage_trainable': (trainable_params / total_params * 100) if total_params > 0 else 0,
            'status': 'FROZEN' if trainable_params == 0 else 'TRAINABLE',
            'expected_status': '✅' if trainable_params == 0 else '❌ SHOULD BE FROZEN'
        }
    
    # 2. Multimodal Projector (should be frozen)  
    projector = None
    if hasattr(model, 'multi_modal_projector'):
        projector = model.multi_modal_projector
    elif hasattr(model, 'mm_projector'):
        projector = model.mm_projector
        
    if projector is not None:
        total_params, trainable_params = count_parameters(projector)
        status['multimodal_projector'] = {
            'name': 'Multimodal Projector',
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen': trainable_params == 0,
            'expected_frozen': True,
            'percentage_trainable': (trainable_params / total_params * 100) if total_params > 0 else 0,
            'status': 'FROZEN' if trainable_params == 0 else 'TRAINABLE',
            'expected_status': '✅' if trainable_params == 0 else '❌ SHOULD BE FROZEN'
        }
    
    # 3. LLM Language Model (should use LoRA)
    if hasattr(model, 'language_model'):
        llm = model.language_model
        total_params, trainable_params = count_parameters(llm)
        
        # Check if LoRA is applied by looking for lora layers
        has_lora = any('lora_' in name for name, _ in model.named_parameters())
        
        status['llm_language_model'] = {
            'name': 'LLM (Language Model)',
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen': trainable_params == 0,
            'expected_frozen': False,
            'percentage_trainable': (trainable_params / total_params * 100) if total_params > 0 else 0,
            'status': 'LoRA ENABLED' if has_lora and trainable_params > 0 else ('FROZEN' if trainable_params == 0 else 'FULLY TRAINABLE'),
            'has_lora': has_lora,
            'expected_status': '✅' if has_lora and trainable_params > 0 else ('❌ SHOULD USE LoRA' if trainable_params == 0 else '⚠️ FULLY TRAINABLE')
        }
    
    # 4. Flamingo Components (trainable, config-dependent)
    flamingo_enabled = flamingo_config and flamingo_config.get('enable_flamingo_processing', False)
    if flamingo_enabled and hasattr(model, 'flamingo_processor'):
        flamingo_processor = model.flamingo_processor
        
        # Break down flamingo components for better clarity
        # 4a. Perceiver Resampler
        if hasattr(flamingo_processor, 'perceiver_resampler'):
            perceiver_total, perceiver_trainable = count_parameters(flamingo_processor.perceiver_resampler)
            status['flamingo_perceiver_resampler'] = {
                'name': 'Flamingo Perceiver Resampler',
                'total_params': perceiver_total,
                'trainable_params': perceiver_trainable,
                'frozen': perceiver_trainable == 0,
                'expected_frozen': False,
                'percentage_trainable': (perceiver_trainable / perceiver_total * 100) if perceiver_total > 0 else 0,
                'status': 'TRAINABLE' if perceiver_trainable > 0 else 'FROZEN',
                'enabled': True,
                'num_latents': getattr(flamingo_processor, 'num_latents', 'Unknown'),
                'perceiver_depth': flamingo_config.get('perceiver_depth', 'Unknown'),
                'expected_status': '✅' if perceiver_trainable > 0 else '❌ SHOULD BE TRAINABLE'
            }
        else:
            status['flamingo_perceiver_resampler'] = {
                'name': 'Flamingo Perceiver Resampler',
                'enabled': False,
                'status': 'NOT FOUND',
                'expected_status': '⚠️ Expected when flamingo enabled'
            }
            
        # 4b. DVP stack (if enabled)
        if hasattr(flamingo_processor, 'dvp') and flamingo_processor.dvp is not None:
            dvp_total, dvp_trainable = count_parameters(flamingo_processor.dvp)
            status['dvp_stack'] = {
                'name': 'DVP Stack',
                'total_params': dvp_total,
                'trainable_params': dvp_trainable,
                'frozen': dvp_trainable == 0,
                'expected_frozen': False,
                'percentage_trainable': (dvp_trainable / dvp_total * 100) if dvp_total > 0 else 0,
                'status': 'TRAINABLE' if dvp_trainable > 0 else 'FROZEN',
                'enabled': True,
                'num_layers': flamingo_config.get('dvp_layers', 'Unknown'),
                'expected_status': '✅' if dvp_trainable > 0 else '❌ SHOULD BE TRAINABLE'
            }
        else:
            dvp_enabled = flamingo_enabled and flamingo_config.get('use_dvp', False)
            status['dvp_stack'] = {
                'name': 'DVP Stack',
                'enabled': dvp_enabled,
                'status': 'DISABLED (Config)' if not dvp_enabled else 'EXPECTED BUT NOT FOUND',
                'expected_status': '✅ (Config Dependent)' if not dvp_enabled else '⚠️ Should exist when enabled'
            }
            
    else:
        status['flamingo_perceiver_resampler'] = {
            'name': 'Flamingo Perceiver Resampler',
            'enabled': False,
            'status': 'DISABLED',
            'expected_status': '✅ (Config Dependent)'
        }
        
        status['dvp_stack'] = {
            'name': 'DVP Stack',
            'enabled': False,
            'status': 'DISABLED',
            'expected_status': '✅ (Config Dependent)'
        }
    
    # 5. Gated Attention Mechanism (trainable, only when flamingo is enabled)
    if flamingo_enabled and hasattr(model, 'gated_attention_layers'):
        gated_layers = model.gated_attention_layers
        total_gated_params = 0
        trainable_gated_params = 0
        
        # Look for gated attention parameters in the flamingo processor
        gated_attention_found = False
        for name, param in model.named_parameters():
            # Check for GatedCrossAttentionBlock parameters in flamingo_processor
            if 'flamingo_processor' in name and 'gated_attention' in name:
                gated_attention_found = True
                total_gated_params += param.numel()
                if param.requires_grad:
                    trainable_gated_params += param.numel()
        
        if gated_attention_found and total_gated_params > 0:
            status['gated_attention_mechanism'] = {
                'name': 'Gated Attention Mechanism',
                'total_params': total_gated_params,
                'trainable_params': trainable_gated_params,
                'frozen': trainable_gated_params == 0,
                'expected_frozen': False,
                'percentage_trainable': (trainable_gated_params / total_gated_params * 100) if total_gated_params > 0 else 0,
                'status': 'TRAINABLE' if trainable_gated_params > 0 else 'FROZEN',
                'enabled': True,
                'layer_indices': sorted(list(gated_layers)),
                'expected_status': '✅' if trainable_gated_params > 0 else '❌ SHOULD BE TRAINABLE'
            }
        else:
            status['gated_attention_mechanism'] = {
                'name': 'Gated Attention Mechanism',
                'enabled': True,
                'status': 'NOT FOUND',
                'expected_status': '⚠️ Expected when flamingo enabled'
            }
    else:
        status['gated_attention_mechanism'] = {
            'name': 'Gated Attention Mechanism',
            'enabled': False,
            'status': 'DISABLED',
            'expected_status': '✅ (Flamingo Dependent)'
        }
    
    return status

def print_component_status(model, flamingo_config: Optional[Dict] = None, rank0_print=print):
    """
    Print detailed component status in a formatted way.
    
    Args:
        model: The loaded model
        flamingo_config: Flamingo configuration if available
        rank0_print: Print function (for distributed training)
    """
    status = get_component_status(model, flamingo_config)
    
    # Print header
    rank0_print("\n" + "="*80)
    rank0_print("                      MODEL COMPONENT STATUS REPORT")
    rank0_print("="*80)
    
    # Calculate total parameters across all components
    total_model_params = sum(p.numel() for p in model.parameters())
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    rank0_print(f"Overall Model Stats:")
    rank0_print(f"  • Total Parameters: {format_parameter_count(total_model_params)}")
    rank0_print(f"  • Trainable Parameters: {format_parameter_count(total_trainable_params)}")
    rank0_print(f"  • Trainable Percentage: {(total_trainable_params/total_model_params*100):.2f}%")
    rank0_print("")
    
    # Print each component
    for component_key, component_info in status.items():
        name = component_info['name']
        
        if 'enabled' in component_info and not component_info['enabled']:
            rank0_print(f"📋 {name}")
            rank0_print(f"    Status: {component_info['status']} {component_info['expected_status']}")
            rank0_print("")
            continue
            
        if 'total_params' in component_info:
            total = component_info['total_params']
            trainable = component_info['trainable_params']
            percentage = component_info['percentage_trainable']
            status_text = component_info['status']
            expected = component_info['expected_status']
            
            rank0_print(f"📋 {name}")
            rank0_print(f"    Parameters: {format_parameter_count(total)} total, {format_parameter_count(trainable)} trainable ({percentage:.2f}%)")
            rank0_print(f"    Status: {status_text} {expected}")
            
            # Add component-specific details
            if component_key == 'flamingo_perceiver_resampler':
                if 'num_latents' in component_info:
                    rank0_print(f"    Num Latents: {component_info['num_latents']}")
                if 'perceiver_depth' in component_info:
                    rank0_print(f"    Perceiver Depth: {component_info['perceiver_depth']}")
            elif component_key == 'gated_attention_mechanism' and 'layer_indices' in component_info:
                rank0_print(f"    Layers: {component_info['layer_indices']}")
            elif component_key == 'dvp_stack' and 'num_layers' in component_info:
                rank0_print(f"    DVP Layers: {component_info['num_layers']}")
                
        else:
            rank0_print(f"📋 {name}")
            rank0_print(f"    Status: {component_info['status']} {component_info['expected_status']}")
            
        rank0_print("")
    
    # Print training strategy summary
    rank0_print("-" * 80)
    rank0_print("TRAINING STRATEGY SUMMARY:")
    
    frozen_components = []
    trainable_components = []
    
    for component_key, component_info in status.items():
        if 'enabled' in component_info and not component_info['enabled']:
            continue
            
        name = component_info['name']
        if 'frozen' in component_info:
            if component_info['frozen']:
                frozen_components.append(name)
            else:
                trainable_components.append(name)
    
    if frozen_components:
        rank0_print(f"  🧊 Frozen Components: {', '.join(frozen_components)}")
    if trainable_components:
        rank0_print(f"  🔥 Trainable Components: {', '.join(trainable_components)}")
        
    rank0_print("="*80)
    rank0_print("")