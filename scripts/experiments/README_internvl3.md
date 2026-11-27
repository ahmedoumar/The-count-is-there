# InternVL3-9B counting replication

Run from the repository root:

```bash
./run_internvl3_seed42.sh
```

The launcher uses seed 42 and checkpoint revision
`5f618513e35a9b85922341b8057feddfc8880e50` (9,138,793,472 parameters).
It runs a 44-image pilot, then extraction, eight training jobs, and all three
correction policies for each of the four synthetic datasets and CountBench.
Completed stages are validated and skipped on restart. A file lock prevents
concurrent duplicate launches. Failures stop the run.

## Runtime

The project-local `.runtime/internvl3` directory contains Transformers 4.48.3,
tokenizers 0.21.4, and huggingface-hub 0.36.0. PyTorch and other dependencies come
from `.vis_arith_proj`. The launcher uses the downloaded pinned checkpoint in
`.cache/internvl3/huggingface` with network access disabled.

To reconstruct these dependencies:

```bash
.vis_arith_proj/bin/python -m pip install --target .runtime/internvl3 --no-deps \
  transformers==4.48.3 tokenizers==0.21.4 huggingface-hub==0.36.0
```

The complete dependency versions, dataset hashes, and source hashes are recorded
in `outputs/internvl3_9b_seed42/manifest.json`.

## Protocol

- BF16 inference, eager attention, original dynamic image tiling (448px, up to
  12 tiles plus thumbnail); batch size 1, greedy decoding, 128 output tokens.
- Activations: last prompt token, embedding output plus 48 decoder block outputs.
  The final block output is before the backbone's final normalization, matching
  the existing InternVL collector. The embedding resolver now uses the backbone's
  public accessor; earlier InternLM runs may contain a zero placeholder at index 0.
- Original per-count balancing and stratified seed-42 splits: synthetic datasets
  936 train / 234 test, CountBench 176 train / 176 test after balancing.
- Original generic counting prompt for extraction, including CountBench, matching
  the existing full-pipeline launcher. Correction uses metadata questions where
  present, as the existing correction code does. This asymmetry is preserved.
- Original 2,000-epoch training settings, all layers, all probe/detector families.
  Each probe type is a separate invocation so each family's artifacts are saved.
- The existing trainer selects the best layer on the test split. This replication
  preserves that protocol for comparison; results must be described as test-selected
  single-seed estimates. It does not introduce independent validation selection.
- Correction uses the paper's `stronger` message: “That's definitely wrong. The
  correct count should be:”. The current working tree's `counting` prompt is not
  used. The prompt override applies only inside this experiment's process.
- Detector-guided, naive, and budget-matched random-K correction use the original
  functions and 512 output tokens. A persistent cache reuses identical greedy
  generations across policies/detectors. Cache keys include image path, original
  response, correction message, question, and token budget.

## Outputs and monitoring

- Progress: `outputs/internvl3_9b_seed42/status.json` and `events.jsonl`.
- Per-stage logs: `outputs/internvl3_9b_seed42/*.log`.
- Pilot: `outputs/internvl3_9b_seed42/pilot_report.json` (smoke-test accuracy is not
  a research estimate; its small probe fit uses 20 epochs).
- Full activations, probes and corrections: `scripts/probing_results_SEED_42/`,
  with `InternVL3-9B` in every experiment artifact name.
- Analysis: `outputs/internvl3_9b_seed42/analysis/` includes CSV tables, layerwise
  PDF/PNG figures, shared-test-example baseline comparisons, and a summary.

The summary script reuses existing paper parsers without changing the main paper
analysis's model list or overwriting its outputs. To summarize a partial run:

```bash
PYTHONPATH="$PWD/.runtime/internvl3:$PWD/scripts" \
  .vis_arith_proj/bin/python scripts/experiments/summarize_internvl3.py --allow-partial
```
