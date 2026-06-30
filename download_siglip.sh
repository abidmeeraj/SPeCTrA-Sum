#!/bin/bash
# Download SigLIP teacher model for VarDPP loss.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIG_FILE="configs/image_text_config.json"
CACHE_DIR=$(python3 -c "
import json, os
try:
    with open('$CONFIG_FILE', 'r') as f:
        config = json.load(f)
    section = config.get('cache', config.get('hpc', {}))
    cache_dir = section.get('cache_directory', '') or os.path.expanduser('~/.cache/huggingface')
    print(os.path.expanduser(cache_dir))
except Exception:
    import os
    print(os.path.expanduser('~/.cache/huggingface'))
")

mkdir -p "$CACHE_DIR"
export XDG_CACHE_HOME="$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"

echo "SigLIP model downloader"
echo "Model: google/siglip-so400m-patch14-384"
echo "Cache: $CACHE_DIR"

if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
elif [ -f ".mms/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .mms/bin/activate
fi

python3 "$SCRIPT_DIR/download_model.py" google/siglip-so400m-patch14-384
