"""Pinned, resumable seed-42 replication using the existing counting pipeline.

Run through run_internvl3_seed42.sh so the project-local 4.48.3 runtime is used.
Every stage validates its artifacts before writing a completion marker.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts'
RUN = ROOT / 'outputs' / 'internvl3_9b_seed42'
RESULTS = SCRIPTS / 'probing_results_SEED_42'
MODEL_ID = 'OpenGVLab/InternVL3-9B'
MODEL = 'InternVL3-9B'
REVISION = '5f618513e35a9b85922341b8057feddfc8880e50'
DATASETS = ['diff_col_diff_shape', 'diff_col_sing_shape', 'sing_col_diff_shape', 'sing_col_sing_shape', 'countbench']
DETECTORS = {4: 'mlp', 5: 'circular_seperately', 6: 'logistic_seperately', 7: 'circular_jointly'}
ARCHES = {0: 'linear', 1: 'mlp', 2: 'logistic', 3: 'circular'}
PAPER_MESSAGE = "That's definitely wrong. The correct count should be:"


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text())


def metadata(dataset):
    return [json.loads(s) for s in (SCRIPTS / 'data' / dataset / 'metadata.jsonl').read_text().splitlines() if s.strip()]


def status(stage, state, **extra):
    data = {'stage': stage, 'state': state, 'pid': os.getpid(), 'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra}
    write_json(RUN / 'status.json', data)
    with (RUN / 'events.jsonl').open('a') as f:
        f.write(json.dumps(data) + '\n')
    print(json.dumps(data), flush=True)


def seed():
    from generate_response_and_activation.get_activation_counting import seed_everything
    seed_everything(42)


def preflight():
    import transformers
    import torch
    from counting_vlm_backend import resolve_counting_image_path
    assert transformers.__version__ == '4.48.3', transformers.__version__
    assert os.environ.get('INTERNVL_REVISION') == REVISION
    assert torch.cuda.is_available(), 'A CUDA GPU is required.'
    datasets = {}
    for dataset in DATASETS:
        rows = metadata(dataset)
        assert len({r['id'] for r in rows}) == len(rows)
        assert all(1 <= r['count'] <= 9 for r in rows)
        missing = [r['id'] for r in rows if not resolve_counting_image_path(r, SCRIPTS / 'data' / dataset)]
        assert not missing, (dataset, missing[:5])
        datasets[dataset] = {'samples': len(rows), 'metadata_sha256': hashlib.sha256((SCRIPTS / 'data' / dataset / 'metadata.jsonl').read_bytes()).hexdigest(), 'test_size': .5 if dataset == 'countbench' else .2}
    source_files = ['scripts/counting_vlm_backend.py', 'scripts/model.py', 'scripts/train/train_probes_on_counting.py', 'scripts/generate_response_and_activation/get_activation_counting.py', 'scripts/self_correction/self_correction_counting.py', 'scripts/experiments/replicate_internvl3.py', 'scripts/experiments/summarize_internvl3.py', 'run_internvl3_seed42.sh']
    manifest = {'model_id': MODEL_ID, 'revision': REVISION, 'seed': 42, 'epochs': 2000, 'datasets': datasets, 'packages': {name: importlib.metadata.version(name) for name in ['torch', 'torchvision', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'scikit-learn', 'timm', 'accelerate']}, 'gpu': torch.cuda.get_device_name(), 'generation_max_new_tokens': 128, 'correction_max_new_tokens': 512, 'correction_message_type': 'stronger', 'correction_message': PAPER_MESSAGE, 'activation': 'last prompt token; embedding then 48 decoder outputs (before final backbone norm)', 'question_field': None, 'question_note': 'Generic object-count prompt during extraction, matching the existing launcher; correction retains metadata questions as in existing code.', 'selection_protocol': 'Existing train/test split; best layer selected on test metrics. Test-selected estimates, not independent held-out selection.', 'source_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in source_files}}
    manifest_path = RUN / 'manifest.json'
    if manifest_path.exists():
        old = load_json(manifest_path)
        if old != manifest:
            # Setup/pilot edits are allowed until a full stage is complete.
            if list((RUN / 'completed').glob('*.json')):
                raise RuntimeError('Manifest changed after completed stages; review before resuming.')
    write_json(manifest_path, manifest)
    status('preflight', 'complete', datasets=datasets)


def verify_activations(dataset, folder=RESULTS, expected=None):
    import torch
    from train.train_probes_on_counting import parse_response
    expected = metadata(dataset) if expected is None else expected
    rows = load_json(folder / f'{MODEL}_{dataset}_responses.json')
    hidden = torch.load(folder / f'{MODEL}_{dataset}_hidden_states.pt', map_location='cpu', weights_only=True)
    ids = [r['id'] for r in expected]
    assert [r['id'] for r in rows] == ids
    assert set(hidden) == set(ids), f'{dataset}: missing activations'
    for row in rows:
        assert isinstance(row.get('model_response'), str) and row['model_response'].strip(), row['id']
        values = hidden[row['id']]
        assert len(values) == 49, (row['id'], len(values))
        assert all(tuple(x.shape) == (1, 1, 4096) and torch.isfinite(x).all() for x in values)
        assert values[0].float().norm().item() > 0, 'Embedding hook captured a zero placeholder'
    return {'samples': len(rows), 'layers': 49, 'hidden_size': 4096, 'baseline_accuracy_all_samples': sum(parse_response(r['model_response']) == r['count'] for r in rows) / len(rows), 'unparsed_responses': sum(parse_response(r['model_response']) == 0 for r in rows)}


def extract(dataset):
    from generate_response_and_activation.get_activation_counting import collect_internvl_activations
    from counting_vlm_backend import load_internvl_model_and_tokenizer
    import torch
    seed()
    model, tokenizer = load_internvl_model_and_tokenizer(MODEL_ID)
    rows = metadata(dataset)
    hidden = collect_internvl_activations(model, tokenizer, rows, str(SCRIPTS / 'data' / dataset))
    assert len(hidden) == len(rows), 'Extraction skipped samples; refusing to train on partial data.'
    path = RESULTS / f'{MODEL}_{dataset}_hidden_states.pt'
    torch.save(hidden, str(path) + '.tmp')
    Path(str(path) + '.tmp').replace(path)
    write_json(RESULTS / f'{MODEL}_{dataset}_responses.json', rows)
    print(json.dumps(verify_activations(dataset)), flush=True)


def verify_training(dataset, probe_type):
    train = load_json(RESULTS / f'training_samples_{dataset}_{MODEL}.json')
    test = load_json(RESULTS / f'testing_samples_{dataset}_{MODEL}.json')
    train_ids, test_ids = {x['id'] for x in train}, {x['id'] for x in test}
    assert train_ids.isdisjoint(test_ids)
    expected_sizes = (176, 176) if dataset == 'countbench' else (936, 234)
    assert (len(train), len(test)) == expected_sizes
    if probe_type < 4:
        arch = ARCHES[probe_type]
        for task in ['gt_probe', 'output_probe']:
            rows = load_json(RESULTS / f'test_{arch}_metadata_{task}_{dataset}_{MODEL}.json')
            assert {r['layer'] for r in rows} == set(range(49)) and len(rows) == 49
            assert list(RESULTS.glob(f'{arch}_{dataset}_{MODEL}_{task}_best_layer_*.pt'))
    else:
        arch = DETECTORS[probe_type]
        rows = load_json(RESULTS / f'test_{arch}_metadata_error_detection_{dataset}_{MODEL}.json')
        assert {r['layer'] for r in rows} == set(range(49)) and len(rows) == 49
        detailed = load_json(RESULTS / f'error_detector_detailed_results_{arch}_{dataset}_{MODEL}.json')
        assert {r['id'] for r in detailed} == test_ids
        assert len(detailed) == len(test_ids)
        assert list(RESULTS.glob(f'error_detector_{arch}_{dataset}_{MODEL}_best_layer_*.pt'))
    comparisons = {}
    for ref in ['InternVL2-1B', 'InternVL2-4B', 'Qwen3-VL-2B-Instruct', 'Qwen3-VL-8B-Instruct']:
        p = RESULTS / f'testing_samples_{dataset}_{ref}.json'
        if p.exists():
            ref_ids = {r['id'] for r in load_json(p)}
            comparisons[ref] = {'same_ids': ref_ids == test_ids, 'intersection': len(ref_ids & test_ids), 'reference_n': len(ref_ids)}
    write_json(RUN / f'split_audit_{dataset}.json', {'train': len(train), 'test': len(test), 'reference_comparisons': comparisons})


def train(dataset, probe_type):
    subprocess.run([sys.executable, '-u', str(SCRIPTS / 'train/train_probes_on_counting.py'), '--probe_type', str(probe_type), '--model_name', MODEL, '--data_dir', str(SCRIPTS / 'data' / dataset), '--seed', '42', '--test_size', '.5' if dataset == 'countbench' else '.2', '--activation_dir', str(RESULTS), '--output_dir', str(RESULTS)], check=True, cwd=SCRIPTS)
    verify_training(dataset, probe_type)


def correction_module():
    # Existing helper imports expect this directory to be importable directly.
    sys.path.insert(0, str(SCRIPTS / 'self_correction'))
    import self_correction_counting as sc
    sc.get_correction_messages = lambda: {'stronger': PAPER_MESSAGE}
    return sc


def correct(dataset):
    from counting_vlm_backend import load_internvl_model_and_tokenizer, resolve_counting_image_path, MODEL_FAMILY_INTERNVL
    sc = correction_module()
    seed()
    model, tokenizer = load_internvl_model_and_tokenizer(MODEL_ID)
    cache_path = RUN / f'correction_cache_{dataset}.json'
    cache = load_json(cache_path) if cache_path.exists() else {}
    original = sc.generate_internvl_response

    def cached_response(model, tokenizer, image_path, prior_response, message, question, max_new_tokens=512):
        # Greedy decoding; identical inputs can reuse the exact generated response
        # across detector-guided, naive and random-K policies.
        key = json.dumps([str(image_path), prior_response, message, question, max_new_tokens])
        if key not in cache:
            cache[key] = original(model, tokenizer, image_path, prior_response, message, question, max_new_tokens)
            assert cache[key].strip(), 'Empty correction response'
            write_json(cache_path, cache)
        return cache[key]

    sc.generate_internvl_response = cached_response
    for detector in DETECTORS.values():
        path = RESULTS / f'error_detector_detailed_results_{detector}_{dataset}_{MODEL}.json'
        rows = load_json(path)
        # The current trainer emits question=null for synthetic data. Historical
        # records omitted the field, allowing correction's BASE_QUESTION default.
        for row in rows:
            if not row.get('question'):
                row.pop('question', None)
        images = {r['id']: resolve_counting_image_path(r, SCRIPTS / 'data' / dataset) for r in rows}
        assert all(images.values())
        tp, fp, tn, fn = sc.categorize_results(rows)
        common = dict(model=model, io_obj=tokenizer, model_family=MODEL_FAMILY_INTERNVL, id_to_image=images, results_file_path=str(path), message_type_arg='stronger', output_dir_arg=str(RESULTS), config={'model_id': MODEL_ID, 'revision': REVISION, 'seed': 42, 'message_type': 'stronger', 'message': PAPER_MESSAGE, 'selection_protocol': 'test-selected layer', 'greedy_response_cache': str(cache_path)})
        sc.evaluate_detector_guided_correction(tp_items=tp, fp_items=fp, tn_items=tn, fn_items=fn, **common)
        sc.evaluate_naive_correction(all_items=rows, **common)
        sc.evaluate_random_k_correction(all_items=rows, k=len(tp) + len(fp), seed=42, **common)
    verify_corrections(dataset)


def verify_corrections(dataset):
    for detector in DETECTORS.values():
        stem = f'error_detector_detailed_results_{detector}_{dataset}_{MODEL}'
        for source_prefix in ['', 'naive_baseline_', 'random_k_']:
            path = RESULTS / f'self_correction_results__msg_stronger__source_{source_prefix}{stem}.json'
            payload = load_json(path)
            assert payload['config']['revision'] == REVISION
            assert payload['message_type'] == 'stronger'
            def check(value):
                if isinstance(value, dict):
                    assert value.get('status') != 'error', value
                    for x in value.values(): check(x)
                elif isinstance(value, list):
                    for x in value: check(x)
            check(payload)


def pilot():
    import torch
    from counting_vlm_backend import load_internvl_model_and_tokenizer, run_internvl_chat_with_all_activations, run_internvl_chat, resolve_counting_image_path, resolve_transformer_layers
    from generate_response_and_activation.get_activation_counting import INTERNVL_QUERY
    from train.train_probes_on_counting import parse_response
    seed()
    model, tokenizer = load_internvl_model_and_tokenizer(MODEL_ID)
    assert len(resolve_transformer_layers(model)) == 48
    report = {'total_parameters': sum(p.numel() for p in model.parameters()), 'datasets': {}, 'samples': []}
    all_hidden, all_counts = [], []
    for dataset in DATASETS:
        rows = metadata(dataset)
        selected = [next(r for r in rows if r['count'] == c).copy() for c in sorted({r['count'] for r in rows})]
        hidden = {}
        for row in selected:
            image = resolve_counting_image_path(row, SCRIPTS / 'data' / dataset)
            started = time.monotonic()
            response, layers = run_internvl_chat_with_all_activations(model, tokenizer, image, INTERNVL_QUERY)
            row['model_response'] = response
            hidden[row['id']] = layers
            assert layers is not None and len(layers) == 49
            assert layers[0].float().norm().item() > 0
            all_hidden.append(layers[24].reshape(-1).float())
            all_counts.append(row['count'])
            report['samples'].append({'dataset': dataset, 'id': row['id'], 'count': row['count'], 'response': response, 'parsed': parse_response(response), 'seconds': time.monotonic() - started})
            print(json.dumps(report['samples'][-1]), flush=True)
        folder = RUN / 'pilot'
        folder.mkdir(exist_ok=True)
        torch.save(hidden, folder / f'{MODEL}_{dataset}_hidden_states.pt')
        write_json(folder / f'{MODEL}_{dataset}_responses.json', selected)
        report['datasets'][dataset] = verify_activations(dataset, folder, selected)
    # Hook registration must leave generated responses unchanged.
    row = metadata(DATASETS[0])[0]
    image = resolve_counting_image_path(row, SCRIPTS / 'data' / DATASETS[0])
    repeated = run_internvl_chat(model, tokenizer, image, INTERNVL_QUERY)
    assert repeated == report['samples'][0]['response']
    sc = correction_module()
    report['correction_example'] = sc.generate_internvl_response(model, tokenizer, image, repeated, PAPER_MESSAGE, sc.BASE_QUESTION)
    assert report['correction_example'].strip()
    # Exercise a real activation-to-probe training path on the pilot examples.
    from model import train_mlp_probe, test_probe_mlp
    X, Y = torch.stack(all_hidden), torch.tensor(all_counts)
    probe = train_mlp_probe(X[:-9], Y[:-9], epochs=20, lr=.001)
    report['pilot_probe_accuracy'] = test_probe_mlp(X[-9:], Y[-9:], probe)
    report['pilot_probe_epochs'] = 20
    report['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
    write_json(RUN / 'pilot_report.json', report)
    status('pilot', 'complete', report=str(RUN / 'pilot_report.json'))


def worker(stage, dataset, probe_type):
    if stage == 'pilot': pilot()
    elif stage == 'extract': extract(dataset)
    elif stage == 'train': train(dataset, probe_type)
    elif stage == 'correct': correct(dataset)
    elif stage == 'report':
        subprocess.run([sys.executable, str(SCRIPTS / 'experiments/summarize_internvl3.py')], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'pilot', 'extract', 'train', 'correct', 'report'], default='all')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--probe-type', type=int, choices=range(8))
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.worker:
        worker(args.stage, args.dataset, args.probe_type)
        return
    lock = (RUN / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    preflight()
    if args.stage != 'all':
        worker(args.stage, args.dataset, args.probe_type)
        return
    stages = [('pilot', None, None)]
    for dataset in DATASETS:
        stages += [('extract', dataset, None)]
        stages += [('train', dataset, p) for p in range(8)]
        stages += [('correct', dataset, None)]
    stages += [('report', None, None)]
    for stage, dataset, probe_type in stages:
        key = '_'.join(str(x) for x in [stage, dataset, probe_type] if x is not None)
        marker = RUN / 'completed' / f'{key}.json'
        if marker.exists():
            if stage == 'extract': verify_activations(dataset)
            elif stage == 'train': verify_training(dataset, probe_type)
            elif stage == 'correct': verify_corrections(dataset)
            elif stage == 'pilot':
                assert len(load_json(RUN / 'pilot_report.json')['samples']) == 44
            print('Skipping completed', key, flush=True)
            continue
        status(key, 'running')
        cmd = [sys.executable, '-u', __file__, '--worker', '--stage', stage]
        if dataset: cmd += ['--dataset', dataset]
        if probe_type is not None: cmd += ['--probe-type', str(probe_type)]
        log = RUN / f'{key}.log'
        started = time.monotonic()
        with log.open('a') as f:
            result = subprocess.run(cmd, cwd=SCRIPTS, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            status(key, 'failed', returncode=result.returncode, log=str(log))
            raise RuntimeError(f'{key} failed; see {log}')
        write_json(marker, {'completed_at': time.time(), 'elapsed_seconds': time.monotonic() - started, 'log': str(log)})
        status(key, 'complete', seconds=time.monotonic() - started)
    status('all', 'complete', results=str(RESULTS))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if RUN.exists():
            status('worker' if '--worker' in sys.argv else 'pipeline', 'failed', error=str(exc))
        traceback.print_exc()
        sys.exit(1)
