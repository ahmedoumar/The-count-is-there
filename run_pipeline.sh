#!/bin/bash
# Do not stop on error
set +e

# Usage:
#   ./run_pipeline.sh <MODEL_ID> <DATASET_NAME> [SEED]
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 <MODEL_ID> <DATASET_NAME> [SEED]"
    echo "Example: $0 Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42"
    exit 1
fi

MODEL_ID="$1"
DATASET_NAME="$2"
SEED="${3:-42}"
OUTPUT_DIR="probing_results_SEED_${SEED}"

# Activate environment
source .vis_arith_proj/bin/activate

# Change to the inner directory where data and scripts are located
cd scripts/

# Ensure output directory exists for every stage of the pipeline
mkdir -p "$OUTPUT_DIR"

# Add current directory to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "========================================"
echo "      Running All Probes & Detectors    "
echo "========================================"
echo "Working Directory: $(pwd)"

# Define Model
# original: export HF_HOME="/workspace/cache/huggingface"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"
# Extract the last part of the model ID for filenames (e.g., Qwen2-VL-2B-Instruct)
MODEL_NAME=$(basename "$MODEL_ID")
BATCH_SIZE=1
if [[ "$DATASET_NAME" == "countbench" ]]; then
    TEST_SIZE="${TEST_SIZE:-0.5}"
else
    TEST_SIZE="${TEST_SIZE:-0.2}"
fi

# Output log file combines MODEL_ID and DATASET_NAME
MODEL_ID_SLUG="${MODEL_ID//\//_}"
OUTPUT_FILE="../nohup_2K_seed_${SEED}_${MODEL_ID_SLUG}_${DATASET_NAME}.out"
exec > >(tee -a "$OUTPUT_FILE") 2>&1

echo "Using Model: $MODEL_ID"
echo "Model Name (for files): $MODEL_NAME"
echo "Dataset Name: $DATASET_NAME"
echo "Log file: $OUTPUT_FILE"
echo "Seed: $SEED"
echo "Output Directory: $OUTPUT_DIR"
echo "Test Split: $TEST_SIZE"

# --- Stages 0-2: activations, probes, error detectors ---
# Set SKIP_TRAINING=1 to reuse existing activations/probes/detectors and run only self-correction.
if [[ "${SKIP_TRAINING:-0}" != "1" ]]; then

    echo -e "\n[0/3] Getting Activations..."
    python3 generate_response_and_activation/get_activation_counting.py --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --batch_size "$BATCH_SIZE" --seed "$SEED" --output_dir "$OUTPUT_DIR"


    echo -e "\n[1/3] Training Standard Probes..."

    echo "-> Ridge Regression Probe (Type 0)"
    python3 -u train/train_probes_on_counting.py --probe_type 0 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Ridge Probe failed, continuing..."

    echo "-> MLP Probe (Type 1)"
    python3 -u train/train_probes_on_counting.py --probe_type 1 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "MLP Probe failed, continuing..."

    echo "-> Logistic Regression Probe (Type 2)"
    python3 -u train/train_probes_on_counting.py --probe_type 2 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Logistic Probe failed, continuing..."

    echo "-> Circular Regression Probe (Type 3)"
    python3 -u train/train_probes_on_counting.py --probe_type 3 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Circular Probe failed, continuing..."


    # --- Error Detectors ---
    echo -e "\n[2/3] Training Error Detectors..."

    echo "-> MLP Error Detector (Type 4)"
    python3 -u train/train_probes_on_counting.py --probe_type 4 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "MLP Error Detector failed, continuing..."

    echo "-> Circular Error Detector (Type 5)"
    python3 -u train/train_probes_on_counting.py --probe_type 5 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Circular Error Detector failed, continuing..."

    echo "-> Logistic Error Detector (Type 6)"
    python3 -u train/train_probes_on_counting.py --probe_type 6 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Logistic Error Detector failed, continuing..."

    echo "-> Circular Error Detector (Jointly) (Type 7)"
    python3 -u train/train_probes_on_counting.py --probe_type 7 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" --test_size "$TEST_SIZE" --activation_dir "$OUTPUT_DIR" --output_dir "$OUTPUT_DIR" || echo "Circular Joint Error Detector failed, continuing..."
else
    echo "SKIP_TRAINING=1: skipping activation extraction, probe and detector training."
fi


# --- Self Correction ---
# --all runs detector-guided + naive + random-K in one model load per detector type.
echo -e "\n[3/3] Running Self-Correction (detector-guided + naive + random-K baselines)..."

echo "-> All modes (MLP Detector)"
python3 -u self_correction/self_correction_counting.py --results_file "$OUTPUT_DIR/error_detector_detailed_results_mlp_${DATASET_NAME}_${MODEL_NAME}.json" --all --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" --output_dir "$OUTPUT_DIR" || echo "Self-Correction (MLP, all modes) failed, continuing..."

echo "-> All modes (Circular Separately Detector)"
python3 -u self_correction/self_correction_counting.py --results_file "$OUTPUT_DIR/error_detector_detailed_results_circular_seperately_${DATASET_NAME}_${MODEL_NAME}.json" --all --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" --output_dir "$OUTPUT_DIR" || echo "Self-Correction (Circular, all modes) failed, continuing..."

echo "-> All modes (Logistic Detector)"
python3 -u self_correction/self_correction_counting.py --results_file "$OUTPUT_DIR/error_detector_detailed_results_logistic_seperately_${DATASET_NAME}_${MODEL_NAME}.json" --all --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" --output_dir "$OUTPUT_DIR" || echo "Self-Correction (Logistic, all modes) failed, continuing..."

echo "-> All modes (Circular Jointly Detector)"
python3 -u self_correction/self_correction_counting.py --results_file "$OUTPUT_DIR/error_detector_detailed_results_circular_jointly_${DATASET_NAME}_${MODEL_NAME}.json" --all --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" --output_dir "$OUTPUT_DIR" || echo "Self-Correction (Circular Jointly, all modes) failed, continuing..."

echo -e "\nAll tasks finished."
