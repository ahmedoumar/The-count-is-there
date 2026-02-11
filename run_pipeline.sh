#!/bin/bash
# Do not stop on error
set +e

# Activate environment
source .vis_arith_proj/bin/activate

# Change to the inner directory where data and scripts are located
cd arithmetic-error-probing

# Add current directory to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "========================================"
echo "      Running All Probes & Detectors    "
echo "========================================"
echo "Working Directory: $(pwd)"

# Define Model
export HF_HOME="/workspace/cache/huggingface"
mkdir -p "$HF_HOME"
MODEL_ID="Qwen/Qwen3-VL-8B-Instruct"
# Extract the last part of the model ID for filenames (e.g., Qwen2-VL-2B-Instruct)
MODEL_NAME=$(basename "$MODEL_ID")
DATASET_NAME="diff_col_diff_shape"
BATCH_SIZE=1
SEED=42

echo "Using Model: $MODEL_ID"
echo "Model Name (for files): $MODEL_NAME"
echo "Dataset Name: $DATASET_NAME"

# --- Probes ---

# echo -e "\n[0/3] Getting Activations..."
# python3 generate_response_and_activation/get_activation_counting.py --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --batch_size "$BATCH_SIZE" --seed "$SEED"


# echo -e "\n[1/3] Training Standard Probes..."

# echo "-> Ridge Regression Probe (Type 0)"
# python3 -u train/train_probes_on_counting.py --probe_type 0 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Ridge Probe failed, continuing..."

# echo "-> MLP Probe (Type 1)"
# python3 -u train/train_probes_on_counting.py --probe_type 1 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "MLP Probe failed, continuing..."

# echo "-> Logistic Regression Probe (Type 2)"
# python3 -u train/train_probes_on_counting.py --probe_type 2 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Logistic Probe failed, continuing..."

# echo "-> Circular Regression Probe (Type 3)"
# python3 -u train/train_probes_on_counting.py --probe_type 3 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Circular Probe failed, continuing..."


# --- Error Detectors ---
# echo -e "\n[2/3] Training Error Detectors..."

# echo "-> MLP Error Detector (Type 4)"
# python3 -u train/train_probes_on_counting.py --probe_type 4 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "MLP Error Detector failed, continuing..."

# echo "-> Circular Error Detector (Type 5)"
# python3 -u train/train_probes_on_counting.py --probe_type 5 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Circular Error Detector failed, continuing..."

# echo "-> Logistic Error Detector (Type 6)"
# python3 -u train/train_probes_on_counting.py --probe_type 6 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Logistic Error Detector failed, continuing..."

# echo "-> Circular Error Detector (Jointly) (Type 7)"
# python3 -u train/train_probes_on_counting.py --probe_type 7 --model_name "$MODEL_NAME" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Circular Joint Error Detector failed, continuing..."


# --- Self Correction ---
echo -e "\n[3/3] Running Self-Correction..."

echo "-> Self-Correction (MLP Detector Results)"
python3 -u self_correction/self_correction_counting.py --results_file "probing_results/error_detector_detailed_results_mlp_${DATASET_NAME}_${MODEL_NAME}.json" --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Self-Correction (MLP) failed, continuing..."

echo "-> Self-Correction (Circular Detector Results)"
python3 -u self_correction/self_correction_counting.py --results_file "probing_results/error_detector_detailed_results_circular_seperately_${DATASET_NAME}_${MODEL_NAME}.json" --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Self-Correction (Circular) failed, continuing..."

echo "-> Self-Correction (Logistic Detector Results)"
python3 -u self_correction/self_correction_counting.py --results_file "probing_results/error_detector_detailed_results_logistic_seperately_${DATASET_NAME}_${MODEL_NAME}.json" --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Self-Correction (Logistic) failed, continuing..."

echo "-> Self-Correction (Circular Jointly Results)"
python3 -u self_correction/self_correction_counting.py --results_file "probing_results/error_detector_detailed_results_circular_jointly_${DATASET_NAME}_${MODEL_NAME}.json" --message_type -1 --model_id "$MODEL_ID" --data_dir "data/$DATASET_NAME" --seed "$SEED" || echo "Self-Correction (Circular Jointly) failed, continuing..."

echo -e "\nAll tasks finished."
