#!/bin/bash
# Do not stop on error
set +e

# Usage:
#   ./run_pipeline_vision.sh <MODEL_ID> <DATASET_NAME> [SEED] [PATCH_AGGREGATION]
# Example:
#   ./run_pipeline_vision.sh Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42
#   ./run_pipeline_vision.sh Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42 last

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "Usage: $0 <MODEL_ID> <DATASET_NAME> [SEED] [PATCH_AGGREGATION]"
    echo "  PATCH_AGGREGATION: 'mean' (default) or 'last'  — Qwen and InternVL models"
    exit 1
fi

MODEL_ID="$1"
DATASET_NAME="$2"
SEED="${3:-42}"
PATCH_AGGREGATION="${4:-mean}"
MODEL_NAME=$(basename "$MODEL_ID")
OUTPUT_DIR="probing_results_VISION_SEED_${SEED}_${MODEL_NAME}_${DATASET_NAME}_${PATCH_AGGREGATION}"

# Activate environment
# source .vis_arith_proj/bin/activate

# Change to the directory where this script lives
cd "$(dirname "$0")"

# Ensure output directory exists for every stage of the pipeline
mkdir -p "$OUTPUT_DIR"

# Add current directory to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/scripts

echo "========================================"
echo "   Running Vision-Encoder Probing       "
echo "========================================"
echo "Working Directory: $(pwd)"

export HF_HOME="/workspace/models"
mkdir -p "$HF_HOME"

BATCH_SIZE=16

MODEL_ID_SLUG="${MODEL_ID//\//_}"
OUTPUT_FILE="../nohup_2K_VISION_seed_${SEED}_${MODEL_ID_SLUG}_${DATASET_NAME}_${PATCH_AGGREGATION}.out"
exec > >(tee -a "$OUTPUT_FILE") 2>&1

echo "Using Model: $MODEL_ID"
echo "Model Name (for files): $MODEL_NAME"
echo "Dataset Name: $DATASET_NAME"
echo "Log file: $OUTPUT_FILE"
echo "Seed: $SEED"
echo "Patch Aggregation: $PATCH_AGGREGATION"
echo "Output Directory: $OUTPUT_DIR"

echo -e "\n[0/3] Getting Vision-Encoder Activations..."
python3 -u ./scripts/get_activation_vision_encoder.py \
  --model_id "$MODEL_ID" \
  --data_dir "./scripts/data/$DATASET_NAME" \
  --batch_size "$BATCH_SIZE" \
  --seed "$SEED" \
  --patch_aggregation "$PATCH_AGGREGATION" \
  --output_dir "$OUTPUT_DIR"

echo -e "\n[1/3] Training Standard Probes on Vision Activations..."

echo "-> Ridge Regression Probe (Type 0)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 0 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Ridge Probe failed, continuing..."

echo "-> MLP Probe (Type 1)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 1 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "MLP Probe failed, continuing..."

echo "-> Logistic Regression Probe (Type 2)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 2 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Logistic Probe failed, continuing..."

echo "-> Circular Regression Probe (Type 3)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 3 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Circular Probe failed, continuing..."

echo -e "\n[2/3] Training Error Detectors on Vision Activations..."

echo "-> MLP Error Detector (Type 4)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 4 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "MLP Error Detector failed, continuing..."

echo "-> Circular Error Detector (Type 5)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 5 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Circular Error Detector failed, continuing..."

echo "-> Logistic Error Detector (Type 6)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 6 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Logistic Error Detector failed, continuing..."

echo "-> Circular Error Detector (Jointly) (Type 7)"
python3 -u scripts/train/train_probes_on_counting.py --probe_type 7 --model_name "$MODEL_NAME" --data_dir "scripts/data/$DATASET_NAME" --seed "$SEED" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" --patch_aggregation "$PATCH_AGGREGATION" || echo "Circular Joint Error Detector failed, continuing..."

echo -e "\n[3/3] (Optional) Self-Correction on Vision Features..."
echo "Note: current vision pipeline does not regenerate model responses, so error-detector-based self-correction may not be meaningful."

echo -e "\nAll VISION tasks finished."

echo -e "\n[Optional] Visualizing Probing Results..."
python3 -u scripts/visualize_probing_results.py --model_prefix "$MODEL_NAME" --data_prefix "$DATASET_NAME" --results_dirs "$OUTPUT_DIR" || echo "Visualization failed, continuing..."

