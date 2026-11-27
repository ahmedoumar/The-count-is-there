# The Count Is There, but Misaligned

Code for **"The Count Is There, but Misaligned: Understanding and Correcting Counting Failures in VLMs"** (Findings of EACL 2027).

[[Paper (arXiv)](https://arxiv.org/abs/2607.09544)]

We probe the hidden states of vision-language models on counting tasks, show that the correct count is often linearly decodable even when the model's answer is wrong, and use probe-based error detectors to trigger self-correction.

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
