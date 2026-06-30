#!/bin/bash

# Run inference with a trained SPeCTrA-Sum checkpoint.
# Usage: bash scripts/run_inference.sh [config_path]

set -e

cd "$(dirname "$0")/.."

CONFIG_FILE="${1:-configs/image_text_config.json}"
OUTPUT_LOG="logs/inference_$(date +%Y%m%d_%H%M%S).log"

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"

if [ -f "activate_env.sh" ]; then
    # shellcheck disable=SC1091
    source activate_env.sh
fi

mkdir -p logs

echo "Starting inference with config: $CONFIG_FILE"
echo "Log file: $OUTPUT_LOG"

python -u src/onevision_inference.py --config "$CONFIG_FILE" > "$OUTPUT_LOG" 2>&1

echo "Inference completed. Log file: $OUTPUT_LOG"
