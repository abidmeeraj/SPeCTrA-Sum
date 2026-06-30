"""
Processor utilities for handling LLaVA-OneVision processor initialization and configuration.
"""

import os
import sys
import json
import tempfile
import shutil
from transformers import AutoProcessor

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _is_offline_mode():
    """Check whether Hugging Face offline mode is enabled."""
    return os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "TRUE", "YES", "ON") or \
           os.environ.get("TRANSFORMERS_OFFLINE", "0") in ("1", "TRUE", "YES", "ON")


def create_clean_processor_config(model_name_or_path, cache_dir=None):
    """
    Create a clean processor config by removing batch_num_images parameter.
    
    Args:
        model_name_or_path: Model identifier or path
        cache_dir: Cache directory for transformers
        
    Returns:
        Path to the cleaned config directory
    """
    print("🔧 Preparing clean processor config to avoid batch_num_images warnings...")
    
    # Respect offline mode when models are already cached locally
    local_only = _is_offline_mode()
    
    try:
        # Create temporary directory for cleaned config
        temp_dir = tempfile.mkdtemp(prefix="clean_processor_")
        
        # First, download/load the original config
        from transformers.utils import cached_file
        
        # Get the preprocessor config file
        try:
            config_file = cached_file(
                model_name_or_path,
                "preprocessor_config.json",
                cache_dir=cache_dir,
                local_files_only=local_only
            )
            
            # Read and modify the config
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            # Remove batch_num_images from image processor config if present
            modified = False
            if 'image_processor' in config:
                if 'batch_num_images' in config['image_processor']:
                    del config['image_processor']['batch_num_images']
                    modified = True
                    print("   ✅ Removed batch_num_images from image_processor config")
            
            # Also check at root level
            if 'batch_num_images' in config:
                del config['batch_num_images']
                modified = True
                print("   ✅ Removed batch_num_images from root config")
                
            # Check for any nested configurations
            for key, value in config.items():
                if isinstance(value, dict) and 'batch_num_images' in value:
                    del value['batch_num_images']
                    modified = True
                    print(f"   ✅ Removed batch_num_images from {key} config")
            
            # Save cleaned config
            clean_config_path = os.path.join(temp_dir, "preprocessor_config.json")
            with open(clean_config_path, 'w') as f:
                json.dump(config, f, indent=2)
                
            if modified:
                print("   🔧 Created cleaned processor config")
                return temp_dir
            else:
                print("   ℹ️  No batch_num_images found in config")
                # Clean up temp dir if no changes needed
                shutil.rmtree(temp_dir)
                return None
                
        except Exception as e:
            print(f"   ⚠️  Could not modify processor config: {e}")
            # Clean up temp dir on error
            shutil.rmtree(temp_dir)
            return None
            
    except Exception as e:
        print(f"❌ Error creating clean processor config: {e}")
        return None


def load_processor_with_clean_config(model_name_or_path, cache_dir=None, **kwargs):
    """
    Load processor with cleaned config to avoid batch_num_images warnings.
    
    Args:
        model_name_or_path: Model identifier or path
        cache_dir: Cache directory for transformers
        **kwargs: Additional arguments for AutoProcessor.from_pretrained
        
    Returns:
        Loaded processor
    """
    clean_config_dir = None
    
    try:
        # Try to create clean config
        clean_config_dir = create_clean_processor_config(model_name_or_path, cache_dir)
        
        if clean_config_dir:
            # Copy other necessary files to temp directory
            from transformers.utils import cached_file
            
            try:
                # Copy tokenizer config if exists
                local_only = _is_offline_mode()
                tokenizer_config = cached_file(
                    model_name_or_path, 
                    "tokenizer_config.json",
                    cache_dir=cache_dir,
                    local_files_only=local_only
                )
                shutil.copy2(tokenizer_config, clean_config_dir)
            except:
                pass  # tokenizer_config.json might not exist
                
            # Load processor from cleaned config directory
            processor = AutoProcessor.from_pretrained(clean_config_dir, **kwargs)
            print("✅ Loaded processor with cleaned config")
            
        else:
            # Fallback to normal loading
            processor = AutoProcessor.from_pretrained(model_name_or_path, cache_dir=cache_dir, **kwargs)
            print("✅ Loaded processor with original config")
            
        # Additional cleanup: Remove batch_num_images from loaded processor if present
        if hasattr(processor, 'image_processor'):
            if getattr(processor.image_processor, "is_fast", False):
                if hasattr(processor.image_processor, 'init_kwargs'):
                    if processor.image_processor.init_kwargs.pop("batch_num_images", None) is not None:
                        print("   🔧 Removed batch_num_images from loaded processor init_kwargs")
                        
        return processor
        
    except Exception as e:
        print(f"❌ Error loading processor: {e}")
        # Fallback to standard loading
        return AutoProcessor.from_pretrained(model_name_or_path, cache_dir=cache_dir, **kwargs)
        
    finally:
        # Clean up temporary directory
        if clean_config_dir and os.path.exists(clean_config_dir):
            try:
                shutil.rmtree(clean_config_dir)
            except:
                pass  # Ignore cleanup errors
