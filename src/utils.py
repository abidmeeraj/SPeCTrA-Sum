"""Utilities for attention backend selection."""

import torch


def detect_flash_attention_support():
    """Return flash_attention_2, sdpa, or eager based on GPU and installed packages."""
    if not torch.cuda.is_available():
        return "eager"

    try:
        from flash_attn import flash_attn_func  # noqa: F401
        flash_attn_available = True
    except ImportError as e:
        print(f"Flash Attention not available: {e}")
        flash_attn_available = False
    except Exception as e:
        print(f"Flash Attention import failed: {e}")
        flash_attn_available = False

    if not flash_attn_available:
        return "sdpa"

    try:
        cuda_major, cuda_minor = torch.cuda.get_device_capability()
        if cuda_major >= 8 or (cuda_major == 7 and cuda_minor >= 5):
            return "flash_attention_2"
        print(
            f"GPU compute capability {cuda_major}.{cuda_minor} does not support Flash Attention. Using SDPA."
        )
        return "sdpa"
    except Exception as e:
        print(f"Error determining GPU capability: {e}")
        return "sdpa"


def get_attention_implementation(prefer_flash_attention=True):
    if prefer_flash_attention:
        return detect_flash_attention_support()
    return "sdpa" if torch.cuda.is_available() else "eager"


def print_attention_info(implementation):
    if implementation == "flash_attention_2":
        try:
            import flash_attn

            version = flash_attn.__version__
            cuda_major, cuda_minor = torch.cuda.get_device_capability()
            print(
                f"Using Flash Attention 2 (v{version}) on GPU with compute capability {cuda_major}.{cuda_minor}"
            )
        except Exception:
            print("Using Flash Attention 2")
    elif implementation == "sdpa":
        print("Using PyTorch scaled_dot_product_attention (SDPA)")
    elif implementation == "eager":
        print("Using standard (eager) attention implementation")
    else:
        print(f"Using attention implementation: {implementation}")
