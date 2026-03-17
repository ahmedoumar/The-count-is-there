# VLM Counting Error Probing

This repository runs and analyzes detector-guided self-correction for counting errors in VLMs (InternVL2 and Qwen3-VL variants), with multi-seed experiment outputs and paper-ready analysis artifacts.

## Repository Layout

- `arithmetic-error-probing/`
  - Core package for data generation, activation extraction, probe/error-detector training, and self-correction.
  - Includes datasets under `data/` and result folders such as:
    - `probing_results_SEED_6`
    - `probing_results_SEED_24`
    - `probing_results_SEED_42`
    - `probing_results_2K_epochs_seed_42`
    - `probing_results_10K_epochs_seed_42`
- `analysis_tmp/paper_analysis/`
  - Reproducible aggregation/statistics/plot pipeline for detector + probe analyses.
- Top-level run scripts:
  - `run_pipeline.sh` (single model + dataset + seed)
  - `run_batch_pipeline.sh` (loops over all datasets for a model, across seeds 6/24/42)
  - `run_online_self_correction_best_probes.sh` (online correction sweep over best detector probes)

## Quick Start

### 1) Environment

Use your Python environment with `torch`, `transformers`, `numpy`, `pandas`, `scipy`, `matplotlib`, and model-specific dependencies.

If you use the local virtual environment:

```bash
source .vis_arith_proj/bin/activate
```

### 2) Run a Single Pipeline Job

```bash
./run_pipeline.sh <MODEL_ID> <DATASET_NAME> [SEED]
```

Example:

```bash
./run_pipeline.sh Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42
```

Supported counting datasets:
- `diff_col_diff_shape`
- `diff_col_sing_shape`
- `sing_col_diff_shape`
- `sing_col_sing_shape`
- `countbench` (CountBench benchmark dataset)

### 3) Run Batch Jobs for One Model

```bash
./run_batch_pipeline.sh Qwen/Qwen3-VL-2B-Instruct
```

This loops over seeds `6 24 42` and all four counting datasets.

### 4) Run Online Self-Correction Sweep

```bash
./run_online_self_correction_best_probes.sh
```

Optional overrides are passed via environment variables, e.g.:

```bash
SEEDS="6 24 42" \
MODELS="Qwen3-VL-2B-Instruct InternVL2-1B InternVL2-4B Qwen3-VL-8B-Instruct" \
PROBES="mlp logistic_seperately circular_seperately circular_jointly" \
./run_online_self_correction_best_probes.sh
```

## Analysis Pipeline

Build the paper analysis tables/plots from run artifacts:

```bash
python analysis_tmp/paper_analysis/build_paper_analysis.py
```

Main outputs are written to:
- `analysis_tmp/paper_analysis/*.csv` (run-level metrics, baseline comparisons, detector/probe summaries)
- `analysis_tmp/paper_analysis/stats_with_fdr.json` (statistical tests with FDR correction)
- `analysis_tmp/paper_analysis/summary_snapshot.json` (summary statistics snapshot)
- `analysis_tmp/paper_analysis/plots/` (publication-ready figures in PDF and PNG formats)
- `analysis_tmp/paper_analysis/plots_svcca/` (SVCCA analysis visualizations)

The pipeline aggregates results across:
- Seeds: 6, 24, 42
- Models: InternVL2-1B, InternVL2-4B, Qwen3-VL-2B-Instruct, Qwen3-VL-8B-Instruct
- Datasets: All four synthetic shape/color counting tasks + CountBench
- Detectors: MLP, logistic (separately), circular (jointly & separately)

See [analysis_tmp/paper_analysis/README.md](analysis_tmp/paper_analysis/README.md) for full options.

## Supported Models

The pipeline has been tested and validated with:
- **Qwen3-VL-2B-Instruct** (2B parameters)
- **Qwen3-VL-8B-Instruct** (8B parameters)
- **OpenGVLab/InternVL2-1B** (1B parameters)
- **OpenGVLab/InternVL2-4B** (4B parameters)

## Notes

- All experiments use three random seeds (6, 24, 42) for reproducibility
- Large intermediate tensors (`*.pt`) are ignored by `.gitignore`
- Run logs are emitted as `nohup_2K_seed_*.out` and `nohup_countbench_full_*.out` at repo root
- The upstream/original project README is in `arithmetic-error-probing/README.md`
- Statistical tests use McNemar exact tests with Benjamini-Hochberg FDR correction
