#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$ROOT_DIR/.cache/internvl3/huggingface"
export HF_MODULES_CACHE="$ROOT_DIR/.cache/internvl3/modules"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export INTERNVL_REVISION=5f618513e35a9b85922341b8057feddfc8880e50
export PYTHONPATH="$ROOT_DIR/.runtime/internvl3:$ROOT_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$ROOT_DIR/.cache/internvl3/matplotlib"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
cd "$ROOT_DIR/scripts"
exec "$ROOT_DIR/.vis_arith_proj/bin/python" -u experiments/replicate_internvl3.py "$@"
