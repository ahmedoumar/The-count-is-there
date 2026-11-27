# The Count Is There, but Misaligned

Code for **"The Count Is There, but Misaligned: Understanding and Correcting Counting Failures in VLMs"** (Findings of EACL 2027).

[[Paper (arXiv)](https://arxiv.org/abs/2607.09544)]

<p align="center">
  <img src="assets/logos/mbzuai.png" alt="MBZUAI" height="55">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <b>DataBayt.ai</b>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/imperial.png" alt="Imperial College London" height="40">
</p>

<p align="center">
  <img src="assets/figure1.png" alt="Overview: representation analysis, causal intervention, and detector-guided self-correction" width="100%">
</p>

## Abstract

Despite strong performance on many multimodal tasks, vision-language models (VLMs) still struggle with basic object counting. We investigate whether this reflects missing internal knowledge or a gap between internal representations and verbalized outputs. Training simple probes on activations from five VLMs across five counting datasets reveals that nonlinear probes can reliably decode ground-truth counts, generated counts, and error labels with different layer-wise profiles. We introduce Weight-SVCCA, a basis-invariant comparison of probe-weight subspaces, and find low similarity between ground-truth- and output-supervised readouts for several probe families, consistent with a readout subspace misalignment hypothesis. We further validate our findings with a causal steering intervention, showing that strengthening the direction of count-identified probes improves model counting performance. Motivated by this result, we propose a detector-guided self-correction method that selectively re-prompts the model only when an internal error detector predicts failure. This simple inference-time intervention improves counting accuracy by up to 15.6 percentage points, without any parameter updates. Our results support activation-based error probing as both a practical tool for improving VLM counting and a mechanistic lens on the gap between internal knowledge and model outputs.

## Key Findings

1. **The count is there.** Nonlinear probes on VLM activations reliably decode the ground-truth count, the model's generated count, and whether the answer is wrong. Each signal has its own layer-wise profile.
2. **But it is misaligned.** Weight-SVCCA, our basis-invariant comparison of probe-weight subspaces, finds low similarity between ground-truth-supervised and output-supervised readouts for several probe families. This is consistent with the correct count living in a readout subspace that is weakly coupled to generation.
3. **The internal signal is causal.** Steering activations along the probe-derived direction improves counting accuracy over a random-direction baseline. The size of the gain depends on the dataset and on the steering strength.
4. **Internal error detectors enable cheap self-correction.** Re-prompting only when an internal error detector predicts a failure improves accuracy over the raw model for every model and dataset, by up to +15.6 pp, with no parameter updates. It also beats a budget-matched random re-prompting baseline in all 20 model–dataset settings. Better detectors give larger gains (Spearman ρ = 0.80 between detector F1 and accuracy gain).

## Results

**The correct count is encoded, but misaligned with the output.** Probes trained on the ground-truth count and on the model's output count learn weakly overlapping weight subspaces (low SVCCA), especially in smaller models and deeper layers.

<p align="center">
  <img src="assets/svcca_depth.png" alt="Same-layer weight-SVCCA between ground-truth and output count probes across relative layer depth" width="80%">
</p>

**Steering along the probe-derived direction can causally improve counting.** For InternVL2-1B, steering beats a random-direction baseline. How much it helps depends on the dataset and on the steering strength α.

<p align="center">
  <img src="assets/causal_steering.png" alt="Causal steering accuracy versus steering strength alpha for InternVL2-1B on four synthetic datasets" width="70%">
</p>

**Detector-guided self-correction improves accuracy for every model and dataset.** Mean counting accuracy (%) over 3 seeds and 4 detectors (paper, Table 1). *Always Repr.* re-prompts every sample; *Random-K* re-prompts a random subset of the same size as the detector's; *Ours* re-prompts only when the error detector flags a likely error. Δ = Ours − Raw (pp). ↓ marks results below Raw.

| Dataset | Model | Raw | Always Repr. | Random-K | Ours (Δ) |
|---|---|---:|---:|---:|---:|
| DC-DS | InternVL2-1B | 26.50 | 23.50 ↓ | 23.97 ↓ | **31.80** (+5.31) |
| | InternVL2-4B | 34.62 | 50.85 | 45.73 | **50.21** (+15.60) |
| | Qwen3-VL-2B | 71.51 | 71.51 | 71.69 | **72.04** (+0.53) |
| | Qwen3-VL-8B | 79.34 | 84.33 | 80.31 | **83.76** (+4.42) |
| DC-SS | InternVL2-1B | 29.77 | 28.21 ↓ | 28.45 ↓ | **35.43** (+5.66) |
| | InternVL2-4B | 39.89 | 44.16 | 43.02 | **43.95** (+4.06) |
| | Qwen3-VL-2B | 71.94 | 72.93 | 72.65 | **72.83** (+0.89) |
| | Qwen3-VL-8B | 92.31 | 94.44 | 92.59 | **94.41** (+2.10) |
| SC-DS | InternVL2-1B | 24.22 | 24.22 | 23.50 ↓ | **30.88** (+6.66) |
| | InternVL2-4B | 43.02 | 47.58 | 46.79 | **50.61** (+7.59) |
| | Qwen3-VL-2B | 61.40 | 62.11 | 61.18 ↓ | **62.46** (+1.07) |
| | Qwen3-VL-8B | 66.95 | 77.49 | 71.94 | **77.49** (+10.54) |
| SC-SS | InternVL2-1B | 23.65 | 30.48 | 28.77 | **35.11** (+11.47) |
| | InternVL2-4B | 39.74 | 44.73 | 43.20 | **45.37** (+5.63) |
| | Qwen3-VL-2B | 69.80 | 70.94 | 70.48 | **71.62** (+1.82) |
| | Qwen3-VL-8B | 90.60 | 92.17 | 90.92 | **92.59** (+1.99) |
| CountBench | InternVL2-1B | 40.15 | 49.24 | 46.78 | **46.97** (+6.82) |
| | InternVL2-4B | 51.33 | 54.73 | 51.66 | **55.11** (+3.79) |
| | Qwen3-VL-2B | 72.92 | 78.79 | 73.67 | **79.31** (+6.39) |
| | Qwen3-VL-8B | 79.92 | 89.02 | 81.11 | **88.59** (+8.66) |

DC/SC = different/single color; DS/SS = different/single shape.

## Setup

Python 3.11. Pinned versions are in `requirements.txt`.

```bash
python3.11 -m venv .vis_arith_proj && source .vis_arith_proj/bin/activate
pip install -r requirements.txt
```

The run scripts activate `.vis_arith_proj`. Models are cached in `$HF_HOME` (default `~/.cache/huggingface`).

## Data

- Synthetic counting sets (in `scripts/data/`): `diff_col_diff_shape`, `diff_col_sing_shape`, `sing_col_diff_shape`, `sing_col_sing_shape`. Regenerate them with `scripts/generate_counting_data.py`.
- CountBench: `scripts/data/countbench/` (prepared with `scripts/prepare_countbench.py`).

## Models

`OpenGVLab/InternVL2-1B`, `OpenGVLab/InternVL2-4B`, `Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`. An InternVL3-9B replication is in `scripts/experiments/` (see its [README](scripts/experiments/README_internvl3.md)).

## Running

```bash
./run_pipeline.sh <MODEL_ID> <DATASET> [SEED]
# e.g.
./run_pipeline.sh Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42
```

The pipeline has four stages:

1. Extract activations (`scripts/generate_response_and_activation/get_activation_counting.py`)
2. Train count probes: ridge, MLP, logistic, circular (`scripts/train/train_probes_on_counting.py`, `--probe_type 0-3`)
3. Train error detectors (`--probe_type 4-7`)
4. Detector-guided self-correction with naive and random-K baselines (`scripts/self_correction/self_correction_counting.py --all`)

To rerun only self-correction on existing detector outputs, set `SKIP_TRAINING=1`:

```bash
SKIP_TRAINING=1 ./run_pipeline.sh Qwen/Qwen3-VL-2B-Instruct diff_col_diff_shape 42
```

Other launchers:

- `run_batch_pipeline.sh <MODEL_ID>`: all four synthetic datasets × seeds 6, 24, 42
- `run_pipeline_parallel.sh <MODEL_ID> [SEED]`: self-correction only, parallelised across datasets (needs trained detectors)
- `run_online_self_correction_best_probes.sh`: online correction using the best probe layers

Results go to `scripts/probing_results_SEED_<seed>/`.

## Analysis

```bash
python analysis/build_paper_analysis.py
```

This aggregates results over seeds, models, datasets and detectors, runs the statistical tests (McNemar exact tests with Benjamini–Hochberg FDR), and writes the tables and figures. The probe-similarity analyses (SVCCA, CKA, matched-layer reliability) are in the same directory. See [analysis/README.md](analysis/README.md) for options.

Additional experiments: `scripts/causal_intervention/` (causal steering of count representations) and `scripts/entropy_baseline_counting.py` (an entropy-based error-detection baseline).

## Acknowledgements

Parts of this code (probe and error-detector training, and self-correction) are adapted from the code of [Probing for Arithmetic Errors in Language Models](https://arxiv.org/abs/2507.12379) (Sun, Stolfo & Sachan, 2025). We thank the authors for releasing it.

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{elshangiti2026counttheremisalignedunderstanding,
      title={The Count Is There, but Misaligned: Understanding and Correcting Counting Failures in VLMs},
      author={Ahmed Oumar El-Shangiti and Abzal Nurgazy and Hilal AlQuabeh and Nikolai Rozanov and Kentaro Inui},
      year={2026},
      eprint={2607.09544},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.09544},
}
```

and the work our code builds on:

```bibtex
@inproceedings{sun-etal-2025-arithmeticerrorprobing,
    title = "Probing for Arithmetic Errors in Language Models",
    author = "Sun, Yucheng  and
      Stolfo, Alessandro  and
      Sachan, Mrinmaya",
    journal      = {CoRR},
    year         = {2025},
    url          = {https://doi.org/10.48550/arXiv.2507.12379},
}
```
