#!/bin/bash
set -euo pipefail

# Usage:
#   ./run_batch_pipeline.sh <MODEL_ID> [--vision]
# Example:
#   ./run_batch_pipeline.sh Qwen/Qwen3-VL-2B-Instruct
#   ./run_batch_pipeline.sh Qwen/Qwen3-VL-2B-Instruct --vision
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 <MODEL_ID> [--vision]"
    echo "Example: $0 Qwen/Qwen3-VL-2B-Instruct"
    echo "         $0 Qwen/Qwen3-VL-2B-Instruct --vision"
    exit 1
fi

MODEL_ID="$1"
PIPELINE_SCRIPT="./run_pipeline.sh"
if [ "${2:-}" == "--vision" ]; then
    PIPELINE_SCRIPT="./run_pipeline_vision.sh"
fi
MODEL_NAME=$(basename "$MODEL_ID")
SEEDS=(6 24 42)
DATASETS=(diff_col_sing_shape diff_col_diff_shape sing_col_diff_shape sing_col_sing_shape)

# cd /workspace/Ahmed/arithmetic-error-probing || exit 1

echo "========================================"
echo "      Running Batch Pipeline Jobs       "
echo "========================================"
echo "Model: $MODEL_ID"
echo "Pipeline: $PIPELINE_SCRIPT"
echo "Seeds (outer loop): ${SEEDS[*]}"
echo "Datasets (inner loop): ${DATASETS[*]}"

for SEED in "${SEEDS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        echo ""
        echo "[$(date)] START seed=$SEED dataset=$DATASET"
        "$PIPELINE_SCRIPT" "$MODEL_ID" "$DATASET" "$SEED"
        echo "[$(date)] END   seed=$SEED dataset=$DATASET"
    done
done

echo ""
echo "Batch pipeline finished."

echo ""
echo "========================================"
echo "   Generating Aggregated Visualizations "
echo "========================================"

SUFFIX=""
if [ "${2:-}" == "--vision" ]; then
    SUFFIX="VISION_"
fi

for DATASET in "${DATASETS[@]}"; do
    # Collect result dirs for all seeds for this dataset
    SEED_DIRS=()
    for SEED in "${SEEDS[@]}"; do
        DIR="probing_results_${SUFFIX}SEED_${SEED}_${MODEL_NAME}_${DATASET}"
        if [ -d "$DIR" ]; then
            SEED_DIRS+=("$DIR")
        fi
    done

    if [ "${#SEED_DIRS[@]}" -eq 0 ]; then
        echo "No result dirs found for dataset=$DATASET, skipping."
        continue
    fi

    VIZ_OUTPUT_DIR="visualizations_${SUFFIX}${MODEL_NAME}_${DATASET}"
    mkdir -p "$VIZ_OUTPUT_DIR"
    echo "[$(date)] Visualizing dataset=$DATASET using ${#SEED_DIRS[@]} seed dir(s)..."
    python3 -u scripts/visualize_probing_results.py \
        --model_prefix "$MODEL_NAME" \
        --data_prefix "$DATASET" \
        --results_dirs "${SEED_DIRS[@]}" \
        --output_dir "$VIZ_OUTPUT_DIR" \
        || echo "Visualization failed for $DATASET, continuing..."
done

echo "All visualizations done."

echo ""
echo "========================================"
echo "   Generating Per-Model Aggregated Plots"
echo "========================================"

# Collect ALL seed × dataset dirs for this model
ALL_DIRS=()
for SEED in "${SEEDS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
        DIR="probing_results_${SUFFIX}SEED_${SEED}_${MODEL_NAME}_${DATASET}"
        if [ -d "$DIR" ]; then
            ALL_DIRS+=("$DIR")
        fi
    done
done

if [ "${#ALL_DIRS[@]}" -gt 0 ]; then
    AGG_OUTPUT_DIR="aggregated_visualizations_${SUFFIX}${MODEL_NAME}"
    mkdir -p "$AGG_OUTPUT_DIR"

    # Per-dataset aggregated plots (3 seeds → confidence bands per dataset)
    for DATASET in "${DATASETS[@]}"; do
        echo "[$(date)] Aggregating per-dataset: $DATASET..."
        python3 -u scripts/visualize_aggregated.py \
            --model_prefix "$MODEL_NAME" \
            --data_prefix "$DATASET" \
            --results_dirs "${ALL_DIRS[@]}" \
            --output_dir "$AGG_OUTPUT_DIR" \
            || echo "Aggregated visualization failed for $DATASET, continuing..."
    done

    # All-datasets aggregated plots (3 seeds × 4 datasets → wider confidence bands)
    echo "[$(date)] Aggregating across all datasets..."
    python3 -u scripts/visualize_aggregated.py \
        --model_prefix "$MODEL_NAME" \
        --results_dirs "${ALL_DIRS[@]}" \
        --output_dir "$AGG_OUTPUT_DIR" \
        || echo "Aggregated visualization (all datasets) failed, continuing..."

    echo "Aggregated plots saved to: $AGG_OUTPUT_DIR"
else
    echo "No result dirs found, skipping aggregated visualization."
fi
