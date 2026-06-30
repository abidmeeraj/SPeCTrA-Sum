#!/usr/bin/env python3
"""
Flamingo configuration utilities for loading flamingo-style parameters from config files.
"""

import json
import os
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


def normalize_flamingo_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Map legacy visual_transformer config keys to DVP naming."""
    if "use_dvp" not in config and "use_visual_transformer" in config:
        config["use_dvp"] = config["use_visual_transformer"]
    if "dvp_layers" not in config and "visual_transformer_layers" in config:
        config["dvp_layers"] = config["visual_transformer_layers"]
    return config


def remap_legacy_dvp_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Rename visual_transformer module keys to dvp for checkpoint compatibility."""
    remapped: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if ".visual_transformer." in key or key.endswith(".visual_transformer"):
            new_key = key.replace(".visual_transformer.", ".dvp.").replace(".visual_transformer", ".dvp")
        else:
            new_key = key
        remapped[new_key] = value
    return remapped

def load_flamingo_config_from_file(
    config_path: str = "configs/image_text_config.json",
    override_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Load flamingo configuration from JSON config file.
    
    Args:
        config_path: Path to the configuration file
        override_config: Optional dictionary to override specific values
    
    Returns:
        Dictionary containing flamingo configuration parameters
    """
    
    # Default fallback configuration
    default_config = {
        "enable_flamingo_processing": True,
        "num_latents": 64,
        "perceiver_depth": 6,
        "gated_attention_layers": [4, 8, 12, 16, 20, 24],
        "ff_mult": 4,
        "max_images": 10,
        "use_data_max_images": True
    }
    
    try:
        # Check if config file exists
        if not os.path.exists(config_path):
            logger.warning(f"Config file {config_path} not found, using default flamingo configuration")
            flamingo_config = default_config.copy()
        else:
            # Load the full configuration
            with open(config_path, 'r') as f:
                full_config = json.load(f)
            
            # Extract flamingo configuration
            flamingo_config = full_config.get("flamingo", {})
            
            # Handle max_images logic
            if flamingo_config.get("use_data_max_images", True):
                data_max_images = full_config.get("data", {}).get("max_images", 10)
                if flamingo_config.get("max_images") is None:
                    flamingo_config["max_images"] = data_max_images
                    logger.info(f"Using data.max_images value: {data_max_images}")
                else:
                    logger.info(f"Overriding data.max_images ({data_max_images}) with flamingo.max_images ({flamingo_config['max_images']})")
            
            # Fill in missing values with defaults
            for key, default_value in default_config.items():
                if key not in flamingo_config:
                    flamingo_config[key] = default_value
                    logger.debug(f"Using default value for {key}: {default_value}")
        
        # Apply any override configuration
        if override_config:
            flamingo_config.update(override_config)
            logger.info(f"Applied override configuration: {override_config}")
        
        # Validate configuration
        flamingo_config = normalize_flamingo_config(flamingo_config)
        _validate_flamingo_config(flamingo_config)
        
        logger.info(f"Loaded flamingo configuration: {flamingo_config}")
        return flamingo_config
        
    except Exception as e:
        logger.error(f"Failed to load flamingo configuration from {config_path}: {e}")
        logger.info("Falling back to default flamingo configuration")
        if override_config:
            default_config.update(override_config)
        return default_config

def _validate_flamingo_config(config: Dict[str, Any]) -> None:
    """
    Validate flamingo configuration parameters.
    
    Args:
        config: Flamingo configuration dictionary
        
    Raises:
        ValueError: If configuration parameters are invalid
    """
    
    # Check required keys
    required_keys = ["enable_flamingo_processing", "num_latents", "perceiver_depth", 
                    "gated_attention_layers", "ff_mult", "max_images"]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required flamingo configuration key: {key}")
    
    # Validate specific parameters
    if config["num_latents"] <= 0:
        raise ValueError(f"num_latents must be positive, got: {config['num_latents']}")
    
    if config["perceiver_depth"] <= 0:
        raise ValueError(f"perceiver_depth must be positive, got: {config['perceiver_depth']}")
    
    if config["max_images"] <= 0:
        raise ValueError(f"max_images must be positive, got: {config['max_images']}")
    
    if config["ff_mult"] <= 0:
        raise ValueError(f"ff_mult must be positive, got: {config['ff_mult']}")
    
    if not isinstance(config["gated_attention_layers"], list):
        raise ValueError(f"gated_attention_layers must be a list, got: {type(config['gated_attention_layers'])}")
    
    # Validate gated attention layers
    for layer in config["gated_attention_layers"]:
        if not isinstance(layer, int) or layer < 0:
            raise ValueError(f"All gated_attention_layers must be non-negative integers, got: {layer}")
    
    logger.debug("Flamingo configuration validation passed")

def get_recommended_config_for_task(task: str = "summarization") -> Dict[str, Any]:
    """
    Get recommended flamingo configuration for specific tasks.
    
    Args:
        task: Task type ("summarization", "qa", "captioning", etc.)
    
    Returns:
        Recommended configuration dictionary
    """
    
    recommendations = {
        "summarization": {
            "enable_flamingo_processing": True,
            "num_latents": 64,  # Good balance for multi-image summarization
            "perceiver_depth": 6,  # Deep enough for complex visual reasoning
            "gated_attention_layers": [4, 8, 12, 16, 20, 24],  # Every 4th layer
            "ff_mult": 4,
            "max_images": 10,  # Good for multi-page documents
        },
        "qa": {
            "enable_flamingo_processing": True,
            "num_latents": 32,  # Lighter for focused Q&A
            "perceiver_depth": 4,
            "gated_attention_layers": [3, 6, 9, 12],  # Every 3rd layer
            "ff_mult": 4,
            "max_images": 5,
        },
        "captioning": {
            "enable_flamingo_processing": True,
            "num_latents": 32,  # Single image typically
            "perceiver_depth": 4,
            "gated_attention_layers": [2, 6, 10, 14],  # Spread across layers
            "ff_mult": 4,
            "max_images": 3,
        }
    }
    
    if task not in recommendations:
        logger.warning(f"No specific recommendations for task '{task}', using 'summarization' defaults")
        task = "summarization"
    
    return recommendations[task].copy()

# Utility function for easy access
def load_flamingo_config(**kwargs) -> Dict[str, Any]:
    """
    Convenience function to load flamingo configuration.
    
    Args:
        **kwargs: Arguments to pass to load_flamingo_config_from_file
    
    Returns:
        Flamingo configuration dictionary
    """
    return load_flamingo_config_from_file(**kwargs)
