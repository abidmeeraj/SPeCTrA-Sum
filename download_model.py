#!/usr/bin/env python3
"""
Model downloader for local or offline use.

This script downloads Hugging Face models to the configured cache directory.

Supported models:
    - llava-hf/llava-onevision-qwen2-7b-ov-hf (LLaVA-OneVision)
    - google/siglip-so400m-patch14-384 (SigLIP)
    - Any other Hugging Face model

Usage:
    python download_model.py llava-hf/llava-onevision-qwen2-7b-ov-hf
    python download_model.py google/siglip-so400m-patch14-384
    bash download_model.sh

Set cache location via configs/image_text_config.json (cache.cache_directory)
or export XDG_CACHE_HOME=~/.cache/huggingface
"""

import os
import sys
import json
import shutil
import torch
from transformers import (
    AutoProcessor, 
    AutoModel,
    LlavaOnevisionForConditionalGeneration, 
    AutoTokenizer
)

def load_config(config_path="configs/image_text_config.json"):
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Config file not found: {config_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing config file: {e}")
        return None

def get_model_info(model_name):
    """Determine model type and download parameters."""
    if "siglip" in model_name.lower():
        return {
            "type": "siglip",
            "model_class": AutoModel,
            "description": "SigLIP vision-language model for embeddings",
            "size_gb": 1.5,
            "dtype": torch.bfloat16,
            "use_attn_implementation": True
        }
    elif "llava" in model_name.lower():
        return {
            "type": "llava",
            "model_class": LlavaOnevisionForConditionalGeneration,
            "description": "LLaVA-OneVision multimodal model",
            "size_gb": 15,
            "dtype": torch.float16,
            "use_attn_implementation": False
        }
    else:
        # Generic fallback
        return {
            "type": "generic",
            "model_class": AutoModel,
            "description": "Generic Hugging Face model",
            "size_gb": 5,
            "dtype": torch.float16,
            "use_attn_implementation": False
        }

def main():
    print("🤗 Hugging Face Model Downloader (HF Cache)")
    print("=" * 50)
    
    # Get model name from command line or use default
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    else:
        # Default to LLaVA-OneVision
        model_name = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
        print("ℹ️  No model specified, using default: LLaVA-OneVision")
        print(f"💡 Usage: python {sys.argv[0]} <model-name>")
        print(f"💡 Example: python {sys.argv[0]} google/siglip-so400m-patch14-384\n")
    
    # Check that cache directory is set (should be done by shell script)
    cache_home = os.environ.get('XDG_CACHE_HOME')
    if not cache_home:
        print("❌ XDG_CACHE_HOME not set!")
        print("💡 Please set: export XDG_CACHE_HOME=\"$HOME/.cache/huggingface\"")
        print(f"💡 Then run: python {sys.argv[0]} {model_name}")
        return 1
        
    print(f"📁 Using cache directory: {cache_home}")
    
    # Verify transformers is using our cache
    from transformers import utils
    print(f"🔧 Transformers cache dir: {utils.TRANSFORMERS_CACHE}")
    
    # Get model information
    model_info = get_model_info(model_name)
    
    print(f"\n🎯 Model: {model_name}")
    print(f"📝 Type: {model_info['type']}")
    print(f"ℹ️  Description: {model_info['description']}")
    print(f"📦 Estimated size: ~{model_info['size_gb']:.1f} GB")
    
    # Check available disk space
    free_space = shutil.disk_usage(cache_home).free
    free_gb = free_space / (1024**3)
    print(f"💿 Available space in cache directory: {free_gb:.1f} GB")
    
    required_space = model_info['size_gb']
    if free_gb < required_space:
        print(f"⚠️  Warning: You may not have enough disk space (needs ~{required_space}GB)")
        response = input("Continue anyway? (y/N): ").strip().lower()
        if response != 'y':
            print("❌ Download cancelled by user.")
            return 1
    
    # Check internet connection
    print("\n🌐 Checking internet connectivity...")
    try:
        import urllib.request
        urllib.request.urlopen('https://huggingface.co', timeout=10)
        print("✅ Internet connection available")
    except Exception as e:
        print(f"❌ No internet connection: {e}")
        return 1
    
    try:
        print(f"\n📥 Downloading {model_name}...")
        estimated_time = int(model_info['size_gb'] * 2)  # ~2 min per GB
        print(f"⏳ This may take ~{estimated_time} minutes...")
        
        # Prepare model loading arguments
        model_kwargs = {
            "torch_dtype": model_info['dtype'],
            "low_cpu_mem_usage": True,
            "device_map": "cpu"  # Don't load to GPU during download
        }
        
        # Add attention implementation for SigLIP
        if model_info['use_attn_implementation']:
            model_kwargs["attn_implementation"] = "sdpa"
        
        # Download model
        print(f"🤖 Downloading {model_info['type']} model...")
        model_class = model_info['model_class']
        model = model_class.from_pretrained(model_name, **model_kwargs)
        print(f"✅ {model_info['type']} model downloaded to cache")
        
        # Download processor
        print("🔤 Downloading processor...")
        processor = AutoProcessor.from_pretrained(model_name)
        print("✅ Processor downloaded to cache")
        
        # Test loading from cache
        print("\n🔍 Testing offline loading...")
        del model, processor  # Clear memory
        
        # Test with local_files_only to ensure it works offline
        model_test = model_class.from_pretrained(
            model_name,
            local_files_only=True,
            **model_kwargs
        )
        processor_test = AutoProcessor.from_pretrained(
            model_name,
            local_files_only=True
        )
        print("✅ Offline loading test successful!")
        
        # Cleanup
        del model_test, processor_test
        
        print(f"\n🎉 {model_name} download complete!")
        print("\nFor offline use:")
        print(f'   export XDG_CACHE_HOME="{cache_home}"')
        print("   export TRANSFORMERS_OFFLINE=1")
        print("   export HF_HUB_OFFLINE=1")
        print(f'   # {model_name} will load from cache automatically')
        print(f"\n📊 Cache location: {cache_home}/huggingface/")
        print(f"\n📑 Model details:")
        print(f"   - Model: {model_name}")
        print(f"   - Type: {model_info['type']}")
        print(f"   - dtype: {model_info['dtype']}")
        if model_info['type'] == 'siglip':
            print("   - Use case: Frozen teacher for VarDPP loss")
            print("   - Embedding dim: 1152")
        elif model_info['type'] == 'llava':
            print("   - Features: Multiple image support, interleaved text+images")
            print("   - Compatible with transformers>=4.49")
        
        return 0
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
