#!/bin/bash

# Environment activation script for SPeCTrA-Sum
# Usage: source activate_env.sh

echo "Activating SPeCTrA-Sum environment..."

if command -v module &>/dev/null; then
    module load python3/3.12.1 2>/dev/null || module load python3 2>/dev/null || true
    module load cuda/12.5.1 2>/dev/null || true
fi

CONFIG_FILE="configs/image_text_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file $CONFIG_FILE not found!"
    return 1 2>/dev/null || exit 1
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

export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"
export XDG_CACHE_HOME="$CACHE_DIR"

if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
elif [ -f ".mms/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .mms/bin/activate
else
    echo "Warning: no virtual environment found. Run ./setup_environment.sh first."
fi

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"

echo "Environment activated."
echo "Cache directory: $CACHE_DIR"
echo "Python: $(which python 2>/dev/null || echo 'not found')"
