#!/bin/bash

# Setup script for SPeCTrA-Sum
# Creates a virtual environment and installs dependencies from requirements.txt

set -e

NON_INTERACTIVE=false
for arg in "$@"; do
    if [ "$arg" = "--yes" ] || [ "$arg" = "-y" ]; then
        NON_INTERACTIVE=true
    fi
done

echo "========================================================"
echo "  SPeCTrA-Sum Environment Setup"
echo "========================================================"
echo "Started at: $(date)"

if command -v module &>/dev/null; then
    echo "Loading optional environment modules..."
    module load python3/3.12.1 2>/dev/null || module load python3 2>/dev/null || true
    module load cuda/12.5.1 2>/dev/null || true
fi

CONFIG_FILE="configs/image_text_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file $CONFIG_FILE not found!"
    exit 1
fi

CACHE_DIR=$(python3 -c "
import json, os, sys
try:
    with open('$CONFIG_FILE', 'r') as f:
        config = json.load(f)
    section = config.get('cache', config.get('hpc', {}))
    cache_dir = section.get('cache_directory', '') or os.path.expanduser('~/.cache/huggingface')
    print(os.path.expanduser(cache_dir))
except Exception as e:
    print(f'Error reading config file: {e}', file=sys.stderr)
    sys.exit(1)
")

echo "Setting up cache directory from config: $CACHE_DIR"
mkdir -p "$CACHE_DIR"

export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"
export XDG_CACHE_HOME="$CACHE_DIR"

echo "Python version: $(python3 --version)"
if command -v nvcc &>/dev/null; then
    echo "CUDA version: $(nvcc --version | grep release | awk '{print $6}')"
fi

VENV_NAME=".venv"
echo "Creating virtual environment: $VENV_NAME"

if [ -d "$VENV_NAME" ]; then
    if [ "$NON_INTERACTIVE" = true ]; then
        echo "Using existing virtual environment."
    else
        read -p "Virtual environment $VENV_NAME already exists. Recreate it? (y/N): " -r
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf "$VENV_NAME"
        else
            echo "Using existing virtual environment."
        fi
    fi
fi

if [ ! -d "$VENV_NAME" ]; then
    python3 -m venv "$VENV_NAME"
    echo "Virtual environment created successfully."
fi

# shellcheck disable=SC1091
source "$VENV_NAME/bin/activate"

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing packages from requirements.txt..."
pip install -r requirements.txt

echo "Installing flash-attn (optional; may require a CUDA toolchain)..."
pip install flash-attn --no-build-isolation || echo "Warning: flash-attn install failed. Training may still work without it."

echo "========================================================"
echo "  Installation Summary"
echo "========================================================"
python --version
python -c 'import torch; print("PyTorch:", torch.__version__)'
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
python -c 'import torch; print("GPU count:", torch.cuda.device_count())'

echo "========================================================"
echo "Environment setup completed."
echo "Activate in future sessions with:"
echo "  source activate_env.sh"
echo "Cache directory: $CACHE_DIR"
echo "========================================================"
echo "Finished at: $(date)"
