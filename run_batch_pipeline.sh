#!/bin/bash
set -euo pipefail

# Usage:
#   ./run_batch_pipeline.sh <MODEL_ID>
# Example:
#   ./run_batch_pipeline.sh Qwen/Qwen3-VL-2B-Instruct
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <MODEL_ID>"
    echo "Example: $0 Qwen/Qwen3-VL-2B-Instruct"
    exit 1
fi

MODEL_ID="$1"
SEEDS=(6 24 42)
DATASETS=(diff_col_sing_shape diff_col_diff_shape sing_col_diff_shape sing_col_sing_shape)

# original: cd /workspace/Ahmed/arithmetic-error-probing || exit 1
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

echo "========================================"
echo "      Running Batch Pipeline Jobs       "
echo "========================================"
echo "Model: $MODEL_ID"
echo "Seeds (outer loop): ${SEEDS[*]}"
echo "Datasets (inner loop): ${DATASETS[*]}"

for SEED in "${SEEDS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        echo ""
        echo "[$(date)] START seed=$SEED dataset=$DATASET"
        ./run_pipeline.sh "$MODEL_ID" "$DATASET" "$SEED"
        echo "[$(date)] END   seed=$SEED dataset=$DATASET"
    done
done

echo ""
echo "Batch pipeline finished."
