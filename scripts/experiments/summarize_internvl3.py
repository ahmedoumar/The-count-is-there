"""Summarize seed-42 replication with the existing paper result parsers."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
# original: sys.path.insert(0, str(ROOT / 'analysis_tmp/paper_analysis'))
sys.path.insert(0, str(ROOT / 'analysis'))
sys.path.insert(0, str(ROOT / 'scripts'))
import build_paper_analysis as analysis
from train.train_probes_on_counting import parse_response
from experiments.replicate_internvl3 import DATASETS, MODEL, RESULTS, RUN, DETECTORS, load_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    out = RUN / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    models = list(analysis.SUPPORTED_MODEL_NAMES) + [MODEL]
    analysis.MODEL_NAME_PATTERN = '|'.join(re.escape(x) for x in models)
    analysis.MODEL_ORDER = models
    analysis.configure_selected_datasets(DATASETS)
    corrections = analysis.parse_correction_runs([RESULTS])
    baselines = analysis.parse_baseline_runs([RESULTS])
    layers, best = analysis.parse_probe_metadata([RESULTS])
    detectors = analysis.parse_detector_layer_metadata([RESULTS])
    frames = {'corrections_seed42': corrections, 'baselines_seed42': baselines, 'probe_layerwise_seed42': layers, 'probe_best_layer_seed42': best, 'detector_layerwise_seed42': detectors}
    for name, frame in frames.items():
        if not frame.empty:
            frame = frame[frame.model.isin(models)].copy()
            # Test-selected layer estimates do not support unqualified inferential claims.
            frame = frame.drop(columns=[c for c in frame if c.startswith('mcnemar_')], errors='ignore')
            frame['selection_note'] = 'best layer selected using test metrics'
            frame.to_csv(out / f'{name}.csv', index=False)
    new_corrections = corrections[corrections.model == MODEL] if not corrections.empty else corrections
    new_layers = layers[layers.model == MODEL] if not layers.empty else layers
    new_detectors = detectors[detectors.model == MODEL] if not detectors.empty else detectors
    completeness = {'detector_correction_runs': len(new_corrections), 'expected_detector_correction_runs': 20, 'probe_layer_rows': len(new_layers), 'expected_probe_layer_rows': 5 * 4 * 2 * 49, 'detector_layer_rows': len(new_detectors), 'expected_detector_layer_rows': 5 * 4 * 49}
    write_json(out / 'completeness.json', completeness)
    if not args.allow_partial:
        assert len(new_corrections) == 20, completeness
        assert len(new_layers) == 5 * 4 * 2 * 49, completeness
        assert len(new_detectors) == 5 * 4 * 49, completeness
        assert len(baselines[baselines.model == MODEL]) == 40
    lines = ['# InternVL3-9B seed-42 replication', '', '**Protocol:** 2,000 training epochs; original balancing and train/test splits; original stronger correction prompt.', '', '**Interpretation:** best layers are selected on test metrics, matching the reference pipeline. These are test-selected single-seed estimates, not independently selected held-out estimates.', '', '## Completion', '', '```json', json.dumps(completeness, indent=2), '```', '', '## InternVL3 correction results', '', '| Dataset | Detector | N | Baseline | Corrected | Change (pp) | Wrong → right | Right → wrong |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in new_corrections.itertuples():
        lines.append(f'| {row.dataset} | {row.detector} | {row.total} | {100*row.accuracy_before:.2f}% | {100*row.accuracy_after:.2f}% | {row.delta_acc_pp:+.2f} | {row.corrected_tp} | {row.introduced_fp_errors} |')
    matched = []
    for dataset in DATASETS:
        new_file = RESULTS / f'testing_samples_{dataset}_{MODEL}.json'
        if not new_file.exists(): continue
        new = {r['id']: r for r in load_json(new_file)}
        for reference in models[:-1]:
            ref_file = RESULTS / f'testing_samples_{dataset}_{reference}.json'
            if not ref_file.exists(): continue
            ref = {r['id']: r for r in load_json(ref_file)}
            ids = sorted(new.keys() & ref.keys())
            if not ids: continue
            assert all(new[i]['count'] == ref[i]['count'] for i in ids)
            matched.append({'dataset': dataset, 'reference': reference, 'common_test_samples': len(ids), 'identical_test_ids': new.keys() == ref.keys(), 'internvl3_accuracy': sum(parse_response(new[i]['model_response']) == new[i]['count'] for i in ids) / len(ids), 'reference_accuracy': sum(parse_response(ref[i]['model_response']) == ref[i]['count'] for i in ids) / len(ids)})
    if matched:
        import pandas as pd
        pd.DataFrame(matched).to_csv(out / 'matched_baseline_comparison.csv', index=False)
        lines += ['', '## Baseline comparisons on shared test examples', '', '| Dataset | Reference | Shared N | Identical splits | InternVL3-9B | Reference |', '|---|---|---:|---|---:|---:|']
        for r in matched:
            lines.append(f"| {r['dataset']} | {r['reference']} | {r['common_test_samples']} | {r['identical_test_ids']} | {100*r['internvl3_accuracy']:.2f}% | {100*r['reference_accuracy']:.2f}% |")
    if not new_layers.empty:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(5, 2, figsize=(12, 17), sharex=True, sharey=True)
        for i, dataset in enumerate(DATASETS):
            for j, task in enumerate(['gt_probe', 'output_probe']):
                ax = axes[i, j]
                frame = new_layers[(new_layers.dataset == dataset) & (new_layers.task == task)]
                for arch, group in frame.groupby('architecture'):
                    group = group.sort_values('layer')
                    ax.plot(group.layer, group.f1, label=arch)
                ax.set(title=f'{dataset}: {task}', xlabel='Activation position (0 = embedding)', ylabel='Macro F1', ylim=(0, 1.02))
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'internvl3_probe_layerwise.pdf')
        fig.savefig(out / 'internvl3_probe_layerwise.png', dpi=150)
        plt.close(fig)
    if not new_detectors.empty:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(5, 1, figsize=(9, 16), sharex=True, sharey=True)
        for ax, dataset in zip(axes, DATASETS):
            frame = new_detectors[new_detectors.dataset == dataset]
            for det, group in frame.groupby('detector'):
                group = group.sort_values('layer')
                ax.plot(group.layer, group.f1, label=det)
            ax.set(title=dataset, xlabel='Activation position (0 = embedding)', ylabel='Detector F1', ylim=(0, 1.02))
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'internvl3_detector_layerwise.pdf')
        fig.savefig(out / 'internvl3_detector_layerwise.png', dpi=150)
        plt.close(fig)
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(completeness), flush=True)


if __name__ == '__main__':
    main()
