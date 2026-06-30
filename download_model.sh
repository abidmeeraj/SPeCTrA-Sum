#!/bin/bash
# Download Hugging Face models into the configured cache directory.

set -e

cd "$(dirname "$0")"

CONFIG_FILE="configs/image_text_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config file not found: $CONFIG_FILE"
    exit 1
fi

CACHE_DIR=$(python3 -c "
import json, os
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)
section = config.get('cache', config.get('hpc', {}))
cache_dir = section.get('cache_directory', '') or os.path.expanduser('~/.cache/huggingface')
print(os.path.expanduser(cache_dir))
")

export XDG_CACHE_HOME="$CACHE_DIR"
export HF_HOME="$CACHE_DIR"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export HF_MODULES_CACHE="$CACHE_DIR/modules"

mkdir -p "$XDG_CACHE_HOME"
echo "Using cache directory: $XDG_CACHE_HOME"

if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
elif [ -f ".mms/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .mms/bin/activate
fi

MODEL_NAME="${1:-llava-hf/llava-onevision-qwen2-7b-ov-hf}"
echo "Downloading model: $MODEL_NAME"
python download_model.py "$MODEL_NAME"

echo "Download complete."
