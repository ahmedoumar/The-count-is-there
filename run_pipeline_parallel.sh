#!/bin/bash
set -euo pipefail

# Parallel wrapper for the current self-correction-only run_pipeline workflow.
# It parallelizes across datasets and message variants while keeping detectors
# sequential within each dataset worker to avoid unbounded GPU fan-out.

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 <MODEL_ID> [SEED]"
    echo "Example: $0 OpenGVLab/InternVL2-1B 42"
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ID="$1"
SEED="${2:-42}"
MODEL_NAME="$(basename "$MODEL_ID")"
OUTPUT_DIR="probing_results_SEED_${SEED}"

DEFAULT_DATASETS=(
    diff_col_diff_shape
    diff_col_sing_shape
    sing_col_diff_shape
    sing_col_sing_shape
)
DEFAULT_MESSAGE_TYPES=(
    strongv2
    counting
)
DETECTORS=(
    mlp
    circular_seperately
    logistic_seperately
    circular_jointly
)

if [[ -n "${DATASETS:-}" ]]; then
    read -r -a DATASET_LIST <<< "${DATASETS}"
else
    DATASET_LIST=("${DEFAULT_DATASETS[@]}")
fi

if [[ -n "${MESSAGE_TYPES:-}" ]]; then
    read -r -a MESSAGE_TYPE_LIST <<< "${MESSAGE_TYPES}"
else
    MESSAGE_TYPE_LIST=("${DEFAULT_MESSAGE_TYPES[@]}")
fi

LOG_DIR="${LOG_DIR:-outputs}"
MAX_DATASET_JOBS="${MAX_DATASET_JOBS:-4}"

if [[ "$LOG_DIR" = /* ]]; then
    LOG_DIR_ABS="$LOG_DIR"
else
    LOG_DIR_ABS="$ROOT_DIR/$LOG_DIR"
fi

log() {
    printf '[%(%F %T)T] %s\n' -1 "$*"
}

run_dataset_worker() {
    local dataset="$1"
    local detector msg results_file job_log dataset_rc=0
    local -a message_pids=()
    local -a message_labels=()

    cd "$ROOT_DIR"
    source .vis_arith_proj/bin/activate
    cd scripts

    export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
    # original: export HF_HOME="/workspace/cache/huggingface"
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

    mkdir -p "$HF_HOME"
    mkdir -p "$OUTPUT_DIR"
    mkdir -p "$LOG_DIR_ABS"

    log "Dataset worker started: dataset=$dataset model=$MODEL_NAME seed=$SEED"

    for detector in "${DETECTORS[@]}"; do
        results_file="$OUTPUT_DIR/error_detector_detailed_results_${detector}_${dataset}_${MODEL_NAME}.json"

        if [[ ! -f "$results_file" ]]; then
            log "Missing detector results file for dataset=$dataset detector=$detector: $(pwd)/$results_file"
            dataset_rc=1
            continue
        fi

        log "Launching message jobs for dataset=$dataset detector=$detector"
        message_pids=()
        message_labels=()

        for msg in "${MESSAGE_TYPE_LIST[@]}"; do
            job_log="$LOG_DIR_ABS/nohup_seed_${SEED}_${MODEL_NAME}_${dataset}_${detector}_${msg}.out"

            (
                set -euo pipefail
                echo "========================================"
                echo "Running self-correction job"
                echo "Model ID: $MODEL_ID"
                echo "Model Name: $MODEL_NAME"
                echo "Dataset: $dataset"
                echo "Detector: $detector"
                echo "Message Type: $msg"
                echo "Seed: $SEED"
                echo "Results File: $results_file"
                echo "Output Dir: $OUTPUT_DIR"
                echo "Log File: $job_log"
                echo "Working Directory: $(pwd)"
                echo "========================================"

                python3 -u self_correction/self_correction_counting.py \
                    --results_file "$results_file" \
                    --all \
                    --message_type "$msg" \
                    --model_id "$MODEL_ID" \
                    --data_dir "data/$dataset" \
                    --seed "$SEED" \
                    --output_dir "$OUTPUT_DIR"
            ) > "$job_log" 2>&1 &

            message_pids+=("$!")
            message_labels+=("$msg")
            log "Spawned dataset=$dataset detector=$detector message=$msg pid=${message_pids[${#message_pids[@]}-1]} log=$job_log"
        done

        for idx in "${!message_pids[@]}"; do
            if wait "${message_pids[$idx]}"; then
                log "Completed dataset=$dataset detector=$detector message=${message_labels[$idx]}"
            else
                log "Failed dataset=$dataset detector=$detector message=${message_labels[$idx]}"
                dataset_rc=1
            fi
        done
    done

    if (( dataset_rc == 0 )); then
        log "Dataset worker finished successfully: dataset=$dataset"
    else
        log "Dataset worker finished with failures: dataset=$dataset"
    fi

    return "$dataset_rc"
}

if ! [[ "$MAX_DATASET_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: MAX_DATASET_JOBS must be a positive integer, got '$MAX_DATASET_JOBS'."
    exit 1
fi

if [[ ! -f "$ROOT_DIR/.vis_arith_proj/bin/activate" ]]; then
    echo "Error: virtual environment not found at $ROOT_DIR/.vis_arith_proj/bin/activate"
    exit 1
fi

if [[ ! -d "$ROOT_DIR/scripts" ]]; then
    echo "Error: scripts directory not found at $ROOT_DIR/scripts"
    exit 1
fi

mkdir -p "$LOG_DIR_ABS"

log "========================================"
log "Running Parallel Self-Correction Wrapper"
log "========================================"
log "Model ID: $MODEL_ID"
log "Model Name: $MODEL_NAME"
log "Seed: $SEED"
log "Datasets: ${DATASET_LIST[*]}"
log "Message Types: ${MESSAGE_TYPE_LIST[*]}"
log "Detectors: ${DETECTORS[*]}"
log "Output Directory: $OUTPUT_DIR"
log "Log Directory: $LOG_DIR_ABS"
log "Max Parallel Dataset Jobs: $MAX_DATASET_JOBS"

overall_rc=0
total_datasets=${#DATASET_LIST[@]}

for ((start = 0; start < total_datasets; start += MAX_DATASET_JOBS)); do
    batch_pids=()
    batch_datasets=()
    batch_end=$((start + MAX_DATASET_JOBS))
    if (( batch_end > total_datasets )); then
        batch_end=$total_datasets
    fi

    log "Starting dataset batch: indices [$start,$((batch_end - 1))]"

    for ((idx = start; idx < batch_end; idx++)); do
        dataset="${DATASET_LIST[$idx]}"
        run_dataset_worker "$dataset" &
        batch_pids+=("$!")
        batch_datasets+=("$dataset")
        log "Spawned dataset worker: dataset=$dataset pid=${batch_pids[${#batch_pids[@]}-1]}"
    done

    for idx in "${!batch_pids[@]}"; do
        if wait "${batch_pids[$idx]}"; then
            log "Dataset batch item finished successfully: dataset=${batch_datasets[$idx]}"
        else
            log "Dataset batch item failed: dataset=${batch_datasets[$idx]}"
            overall_rc=1
        fi
    done
done

if (( overall_rc == 0 )); then
    log "Parallel wrapper finished successfully."
else
    log "Parallel wrapper finished with failures."
fi

exit "$overall_rc"
