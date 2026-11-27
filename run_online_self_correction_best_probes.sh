#!/usr/bin/env bash
set -u -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# original: PROJECT_DIR="${ROOT_DIR}/arithmetic-error-probing"
PROJECT_DIR="${ROOT_DIR}/scripts"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "${PROJECT_DIR}" ]]; then
  echo "[ERROR] Expected project directory not found: ${PROJECT_DIR}" >&2
  exit 1
fi

# Optional: auto-activate local venv if present.
if [[ -f "${ROOT_DIR}/.vis_arith_proj/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.vis_arith_proj/bin/activate"
fi

# Defaults can be overridden via env vars.
SEEDS_STR="${SEEDS:-6 24 42}"
DATASETS_STR="${DATASETS:-diff_col_diff_shape diff_col_sing_shape sing_col_diff_shape sing_col_sing_shape}"
MODELS_STR="${MODELS:-Qwen3-VL-2B-Instruct InternVL2-1B InternVL2-4B Qwen3-VL-8B-Instruct}"
PROBES_STR="${PROBES:-mlp logistic_seperately circular_seperately circular_jointly}"

MESSAGE_TYPE="${MESSAGE_TYPE:-stronger}"
BASELINE_SOURCE="${BASELINE_SOURCE:-regenerate}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
LAYER_INDEXING="${LAYER_INDEXING:-hidden_state}"

read -r -a SEEDS <<<"${SEEDS_STR}"
read -r -a DATASETS <<<"${DATASETS_STR}"
read -r -a MODELS <<<"${MODELS_STR}"
read -r -a PROBES <<<"${PROBES_STR}"

model_id_for() {
  case "$1" in
    Qwen3-VL-2B-Instruct) echo "Qwen/Qwen3-VL-2B-Instruct" ;;
    InternVL2-1B) echo "OpenGVLab/InternVL2-1B" ;;
    InternVL2-4B) echo "OpenGVLab/InternVL2-4B" ;;
    Qwen3-VL-8B-Instruct) echo "Qwen/Qwen3-VL-8B-Instruct" ;;
    *)
      echo "" ;;
  esac
}

requires_qwen3_support=0
for model_name in "${MODELS[@]}"; do
  case "${model_name}" in
    Qwen3-VL-*) requires_qwen3_support=1 ;;
  esac
done

if [[ ${requires_qwen3_support} -eq 1 ]]; then
  if ! "${PYTHON_BIN}" - <<'PY'
import sys
try:
    import transformers
except Exception as exc:
    print(f"[ERROR] Could not import transformers: {exc}")
    sys.exit(1)

if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    print(
        f"[ERROR] Qwen3 support missing in transformers {transformers.__version__}: "
        "Qwen3VLForConditionalGeneration not found."
    )
    print('[ERROR] Install: pip install --upgrade "transformers>=4.57.0" qwen-vl-utils')
    print("[ERROR] Or:      pip install --upgrade git+https://github.com/huggingface/transformers.git")
    sys.exit(1)

print(f"[INFO] Qwen3 support check passed (transformers {transformers.__version__}).")
PY
  then
    echo "[ERROR] Aborting before batch loop due to missing Qwen3 runtime support."
    exit 1
  fi
fi

echo "[INFO] Running self_correction_online_counting over all seed/model/dataset/probe combinations"
echo "[INFO] Seeds: ${SEEDS[*]}"
echo "[INFO] Datasets: ${DATASETS[*]}"
echo "[INFO] Models (ordered): ${MODELS[*]}"
echo "[INFO] Probe families: ${PROBES[*]}"

total_jobs=0
failed_jobs=0
skipped_jobs=0

for seed in "${SEEDS[@]}"; do
  seed_dir="${PROJECT_DIR}/probing_results_SEED_${seed}"
  if [[ ! -d "${seed_dir}" ]]; then
    echo "[WARN] Missing seed directory, skipping: ${seed_dir}"
    continue
  fi

  for dataset in "${DATASETS[@]}"; do
    data_dir="${PROJECT_DIR}/data/${dataset}"

    for model_name in "${MODELS[@]}"; do
      model_id="$(model_id_for "${model_name}")"
      if [[ -z "${model_id}" ]]; then
        echo "[WARN] Unknown model_name='${model_name}', skipping"
        continue
      fi

      test_meta_file="${seed_dir}/testing_samples_${dataset}_${model_name}.json"
      if [[ ! -f "${test_meta_file}" ]]; then
        echo "[WARN] Missing test metadata, skipping model/dataset: ${test_meta_file}"
        continue
      fi

      for probe_arch in "${PROBES[@]}"; do
        shopt -s nullglob
        probe_matches=("${seed_dir}/error_detector_${probe_arch}_${dataset}_${model_name}_best_layer_"*.pt)
        shopt -u nullglob

        if [[ ${#probe_matches[@]} -eq 0 ]]; then
          echo "[WARN] No probe checkpoint found for seed=${seed}, dataset=${dataset}, model=${model_name}, probe=${probe_arch}"
          ((skipped_jobs+=1))
          continue
        fi

        if [[ ${#probe_matches[@]} -gt 1 ]]; then
          mapfile -t probe_matches < <(printf '%s\n' "${probe_matches[@]}" | sort)
          echo "[WARN] Multiple checkpoints found; using first sorted match: ${probe_matches[0]}"
        fi

        probe_path="${probe_matches[0]}"

        echo
        echo "[RUN] seed=${seed} dataset=${dataset} model=${model_name} probe=${probe_arch}"
        echo "      probe_path=${probe_path}"

        ((total_jobs+=1))
        if ! "${PYTHON_BIN}" "${PROJECT_DIR}/self_correction/self_correction_online_counting.py" \
          --model_id "${model_id}" \
          --probe_path "${probe_path}" \
          --test_meta_file "${test_meta_file}" \
          --data_dir "${data_dir}" \
          --seed "${seed}" \
          --message_type "${MESSAGE_TYPE}" \
          --baseline_source "${BASELINE_SOURCE}" \
          --max_new_tokens "${MAX_NEW_TOKENS}" \
          --layer_indexing "${LAYER_INDEXING}"; then
          echo "[ERROR] Job failed for seed=${seed}, dataset=${dataset}, model=${model_name}, probe=${probe_arch}"
          ((failed_jobs+=1))
        fi
      done
    done
  done
done

echo
echo "[DONE] total_jobs=${total_jobs} failed_jobs=${failed_jobs} skipped_jobs=${skipped_jobs}"

if [[ ${failed_jobs} -gt 0 ]]; then
  exit 1
fi
