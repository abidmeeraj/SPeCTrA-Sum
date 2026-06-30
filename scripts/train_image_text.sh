#!/bin/bash

# Train SPeCTrA-Sum on image-text summarization data.

set -e

cd "$(dirname "$0")/.."

CONFIG_PATH="${CONFIG_PATH:-configs/image_text_config.json}"
NUM_GPUS="${NUM_GPUS:-1}"
LOG_DIR="logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_image_text_${TIMESTAMP}.log"

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"

if [ -f "activate_env.sh" ]; then
    # shellcheck disable=SC1091
    source activate_env.sh
fi

mkdir -p "$LOG_DIR"
echo "Logging to: $LOG_FILE"
echo "Configuration: $CONFIG_PATH"
echo "Number of GPUs: $NUM_GPUS"

CONFIG_OUTPUT_DIR=$(python3 -c "
import json
with open('$CONFIG_PATH') as f:
    print(json.load(f).get('training', {}).get('output_dir', 'checkpoints'))
")
mkdir -p "$CONFIG_OUTPUT_DIR"

if [ "$NUM_GPUS" -eq 1 ]; then
    python src/train/train_onevision.py --config "$CONFIG_PATH" >> "$LOG_FILE" 2>&1
else
    torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
        src/train/train_onevision.py --config "$CONFIG_PATH" >> "$LOG_FILE" 2>&1
fi

TRAIN_STATUS=$?
echo "Training finished with status: $TRAIN_STATUS"
echo "Log file: $LOG_FILE"
exit $TRAIN_STATUS
