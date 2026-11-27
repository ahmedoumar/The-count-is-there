# Paper Analysis Pipeline (Detectors + Probes)

This directory contains a reproducible analysis pipeline for:
- detector-guided correction results from `probing_results_SEED_{6,24,42}`
- detector and probe metrics from structured metadata inside `probing_results_SEED_*`
- probe training results for both `gt_probe` and `output_probe`
- appendix comparison of `2K` vs `10K` epoch artifacts

## Run

From repo root:

```bash
python analysis_tmp/paper_analysis/build_paper_analysis.py
```

Optional arguments:

```bash
python analysis_tmp/paper_analysis/build_paper_analysis.py \
  --seed_results_glob "scripts/probing_results_SEED_*" \
  --epoch2k_dir "scripts/probing_results_2K_epochs_seed_42" \
  --epoch10k_dir "scripts/probing_results_10K_epochs_seed_42" \
  --out_dir "analysis_tmp/paper_analysis" \
  --bootstrap_samples 10000 \
  --perm_samples 200000 \
  --seed 20260218
```

To build CountBench-only probe plots:

```bash
python analysis_tmp/paper_analysis/build_paper_analysis.py \
  --seed_results_glob "scripts/probing_results_SEED_*" \
  --datasets countbench \
  --out_dir analysis_tmp/paper_analysis/countbench
```

To run CountBench weight-SVCCA only:

```bash
python analysis_tmp/paper_analysis/svcca_probe_comparison.py \
  --all_seeds \
  --datasets countbench \
  --no_activations \
  --output_csv analysis_tmp/paper_analysis/countbench/svcca_countbench_weight.csv
```

Then plot the CountBench weight-SVCCA results:

```bash
python analysis_tmp/paper_analysis/plot_svcca.py \
  --csv analysis_tmp/paper_analysis/countbench/svcca_countbench_weight.csv \
  --datasets countbench \
  --metrics weight_svcca \
  --out_dir analysis_tmp/paper_analysis/countbench/plots_svcca
```

## Generated Artifacts

### Tables / Data
- `run_level_metrics.csv`
- `baseline_comparison.csv`
- `baseline_summary.csv`
- `summary_by_model_dataset_detector.csv`
- `global_detector_summary.csv`
- `pairwise_detector_tests.csv`
- `model_pair_tests.csv`
- `dataset_pair_tests.csv`
- `probe_layerwise_metrics.csv`
- `probe_best_layer_summary.csv`
- `probe_gt_vs_output_tests.csv`
- `probe_to_correction_links.csv`
- `detector_layerwise_metrics.csv`
- `epoch_2k_vs_10k_appendix.csv`
- `stats_with_fdr.json`
- `summary_snapshot.json`

### Figures
All figures are written to `analysis_tmp/paper_analysis/plots/` as both `.pdf` and `.png`:
- `fig_detector_global_forest`
- `fig_detector_heatmap_model_dataset`
- `fig_f1_vs_delta_scatter`
- `fig_tp_fp_tradeoff`
- `fig_error_detector_probe_layerwise_f1`
- `fig_error_detector_probe_best_f1_bars`
- `fig_probe_layerwise_curves_gt_probe`
- `fig_probe_layerwise_curves_output_probe`
- `fig_probe_best_f1_bars_gt_probe`
- `fig_probe_best_f1_bars_output_probe`
- `fig_probe_best_acc_bars_gt_probe`
- `fig_probe_best_acc_bars_output_probe`
- `fig_probe_gt_minus_output_heatmap`
- `fig_probe_best_layer_index_distribution_gt_probe`
- `fig_probe_best_layer_index_distribution_output_probe`
- `fig_probe_vs_correction_scatter`

The `fig_probe_best_acc_bars_*` files are kept as legacy aliases; their content is now F1-based.

## Statistical Notes

- Primary endpoint: `delta_acc_pp`
- McNemar exact tests are computed from per-run discordant transitions:
  - `introduced_fp_errors` vs `corrected_tp`
- Pairwise comparisons use paired permutation tests.
- BH-FDR correction is applied within test families and reported in `stats_with_fdr.json`.
- Spearman correlations are evaluated with permutation p-values.

## Initialization-Only Probe Reliability

The canonical reliability artifact now isolates probe initialization. Every
GT-GT and output-output comparison uses the seed-42 train/test split, the same
ordered activation tensors, layer, objective, architecture, optimizer, and
2,000-epoch full-batch recipe. Only the initialization seed varies over
`6`, `24`, and `42`. The three unordered seed pairs are descriptive repeated
comparisons because they share fitted probes.

A non-sharded reproduction can be run with:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python \
  analysis_tmp/paper_analysis/train_matched_layer_probes.py \
  --run-dir analysis_tmp/paper_analysis/matched_layer_initialization_probes_8layers_v1 \
  --run-id matched_layer_initialization_probes_8layers_v1 \
  --fixed-split-seed 42 \
  --seeds 6 24 42 \
  --num-layers 8 \
  --epochs 2000 \
  --fingerprint sha256 \
  --deterministic
```

Analyze and plot with:

```bash
python analysis_tmp/paper_analysis/analyse_matched_layer_reliability.py \
  --source-run analysis_tmp/paper_analysis/matched_layer_initialization_probes_8layers_v1 \
  --output-run analysis_tmp/paper_analysis/matched_layer_weight_reliability_8layers_v1 \
  --run-id matched_layer_weight_reliability_8layers_v1

python analysis_tmp/paper_analysis/plot_matched_layer_reliability_paper.py \
  --pairwise analysis_tmp/paper_analysis/matched_layer_weight_reliability_8layers_v1/tables/pairwise_weight_similarity.csv \
  --out-dir analysis_tmp/paper_analysis/matched_layer_weight_reliability_8layers_v1/figures/paper
```

This analysis reports only GT-GT and output-output similarities. Its figure
directory is PDF-only and contains three aggregate figures plus ten
single-dataset depth figures: one SVCCA and one CKA figure for each dataset.
All reliability figures show only circular, logistic, and MLP probes; linear
remains available in the numerical tables as a diagnostic.

### Canonical Matched-Layer Artifacts

Only these four matched-layer directories are current:

- `matched_layer_initialization_probes_8layers_v1`: self-contained fixed-split checkpoints.
- `matched_layer_weight_reliability_8layers_v1`: initialization-only GT-GT and output-output reliability.
- `matched_layer_weight_svcca_8layers_v1`: paired same-layer GT-vs-output Weight-SVCCA.
- `matched_layer_weight_cka_8layers_v1`: paired same-layer GT-vs-output Weight-CKA.

For both GT-vs-output analyses, each pair has the same split (`42`), model,
dataset, layer, probe architecture, training recipe, and initialization seed.
Only the training labels differ between `gt_probe` and `output_probe`.

```bash
python analysis_tmp/paper_analysis/analyse_matched_layer_probes.py \
  --run-dir analysis_tmp/paper_analysis/matched_layer_initialization_probes_8layers_v1 \
  --output-run analysis_tmp/paper_analysis/matched_layer_weight_svcca_8layers_v1 \
  --run-id matched_layer_weight_svcca_8layers_v1

python analysis_tmp/paper_analysis/analyse_matched_layer_probes_cka.py \
  --source-run analysis_tmp/paper_analysis/matched_layer_initialization_probes_8layers_v1 \
  --output-run analysis_tmp/paper_analysis/matched_layer_weight_cka_8layers_v1 \
  --run-id matched_layer_weight_cka_8layers_v1
```

Each GT-vs-output table contains 1,920 pairs and each metric directory contains
22 PDF figures, including five single-dataset depth profiles. Every canonical
figure shows only logistic, MLP, and circular probes; linear remains available
in the result tables as a diagnostic. The dataset-by-probe figures show all five
datasets in separate panels for the four models. Each annotated
heatmap cell averages the eight prescribed layers within each initialization
seed, then averages the three seed estimates. Both metrics use a fixed `0-1`
color scale.
Weight-SVCCA uses ranks `1/2/8/8` for linear/circular/logistic/MLP;
Weight-CKA has no truncation.
