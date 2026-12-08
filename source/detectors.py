"""Native V3 scoring. Enabled detectors come only from config.json's registry."""
from __future__ import annotations
import argparse
import copy
import math
import re
from workflow import EXPECTED, RunStore, StoreError
from collections import defaultdict
from pathlib import Path

from project import (ROOT, atomic_json, code_hashes, conditions, digest, inspect_asset,
                     load_config, read_json, read_jsonl, registry, resolve_path)


def build_views(rows, config, tokenizer, seeds):
    names = conditions()
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate sample ID')
    encoded = {r['sample_id']: tokenizer.encode(r['final_text'], add_special_tokens=False) for r in rows}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['task_id']].append(row)
    expected = {(name, seed) for name in names for seed in seeds} | {('human', None)}
    common = {}
    for task_id, block in grouped.items():
        observed = {(r['condition'], r['seed']) for r in block}
        if len(observed) != len(block):
            raise ValueError('Duplicate task/condition/seed')
        if observed == expected and all(r['generation_status'] in ['success', 'human_reference'] for r in block):
            common[task_id] = min(config['detection']['primary_max_gpt2_tokens'],
                                  *(len(encoded[r['sample_id']]) for r in block))
    result = []
    minimum = config['detection']['minimum_gpt2_tokens']
    for row in rows:
        ids = encoded[row['sample_id']]
        views = {}
        for view in config['detection']['views']:
            if view == 'native_full':
                count, text = len(ids), row['final_text']
            elif view == 'primary':
                count = min(len(ids), config['detection']['primary_max_gpt2_tokens'])
                text = tokenizer.decode(ids[:count], clean_up_tokenization_spaces=False)
            elif view == 'matched':
                # Calibration humans retain their primary prefix. Test matched AUROC
                # uses only the human associated with a complete measured question.
                count = min(len(ids), config['detection']['primary_max_gpt2_tokens']) if row['split'] == 'calibration' else common.get(row['task_id'], 0)
                text = tokenizer.decode(ids[:count], clean_up_tokenization_spaces=False)
            else:
                raise ValueError('Unknown view')
            status = 'success'
            if row['generation_status'] not in ['success', 'human_reference']:
                status = 'generation_failure'
            elif view == 'matched' and row['split'] != 'calibration' and row['task_id'] not in common:
                status = 'incomplete_question_block'
            elif count < minimum:
                status = 'too_short'
            views[view] = {'status': status, 'gpt2_tokens': count, 'observed_text': text,
                           'truncated': count < len(ids), 'text_sha256': digest(text.encode('utf-8')),
                           'scores': {}, 'detector_status': {}, 'audit': {}}
        result.append({**copy.deepcopy(row), 'views': views})
    return result


def score_records(rows, config, tokenizer, backend_factory, *, seeds, cache_dir=None, mode='live', generation_rows_verified=False):
    """The same registry drives scoring and analysis. Test factories never load models."""
    detectors = registry(config)
    evaluation_splits = {r['split'] for r in rows if r['label'] == 1}
    if len(evaluation_splits) != 1:
        raise ValueError('Score one generation split at a time')
    views = build_views(rows, config, tokenizer, seeds)
    signature = digest({'mode': mode, 'config': config, 'rows': rows, 'seeds': seeds, 'code': code_hashes()})
    for name, spec in detectors.items():
        cache_path = Path(cache_dir) / signature / (name + '.json') if cache_dir else None
        cache = read_json(cache_path) if cache_path and cache_path.exists() else {'signature': signature, 'values': {}, 'values_sha256': digest({})}
        if cache['signature'] != signature or cache.get('values_sha256') != digest(cache['values']):
            raise ValueError('Scoring cache signature differs')
        backend = None
        try:
            for index, row in enumerate(views):
                for view in row['views'].values():
                    if view['status'] != 'success':
                        view['detector_status'][name] = view['status']
                        continue
                    key = view['text_sha256']
                    if key not in cache['values']:
                        if backend is None:
                            backend = backend_factory(spec, config)
                        value = backend.score(view['observed_text'])
                        if not isinstance(value, dict) or not isinstance(value.get('score'), (float, int)) or not math.isfinite(value['score']):
                            raise ValueError('Nonfinite or malformed detector output: ' + name)
                        cache['values'][key] = value
                    value = cache['values'][key]
                    if not math.isfinite(value['score']):
                        raise ValueError('Nonfinite cached detector score')
                    view['scores'][name] = float(value['score'])
                    view['detector_status'][name] = 'success'
                    view['audit'][name] = copy.deepcopy(value.get('audit', {}))
                if cache_path and index % 25 == 0:
                    cache['values_sha256'] = digest(cache['values'])
                    atomic_json(cache_path, cache)
            if cache_path:
                cache['values_sha256'] = digest(cache['values'])
                atomic_json(cache_path, cache)
        finally:
            if backend is not None:
                backend.close()
    bundle = {'experiment_id': 'v3', 'mode': mode, 'signature': signature, 'registry': detectors,
            'generation_rows_verified': generation_rows_verified,
            'evaluation_split': next(iter(evaluation_splits)), 'device': config['detection']['device'],
            'config_sha256': digest(config), 'code': code_hashes(), 'seeds': seeds, 'conditions': conditions(),
            'views': config['detection']['views'], 'rows': views,
            'direction': 'Raw AI-positive/native statistics. No data-selected sign flipping.'}
    bundle['payload_sha256'] = digest(bundle)
    return bundle


def load_generation_rows(path):
    manifest = read_json(Path(path) / 'manifest.json')
    inputs = manifest['inputs']
    if inputs['mode'] != 'live':
        raise ValueError('Simulated generation cannot be scored as a real experiment')
    path = Path(path)
    store = RunStore(path, inputs)
    if store.signature != manifest['signature']:
        raise ValueError('Generation manifest checksum mismatch')
    planned = {t['task_id']: t['split'] for t in inputs['tasks']}
    outputs = path / 'outputs.json'
    rows = read_json(outputs) if outputs.exists() else []
    seen = set()
    for row in rows:
        task, name, seed = row['task_id'], row['condition'], row['seed']
        identity = (task, name, seed)
        sample = f'{task}:{name}:{seed}'
        if (task not in planned or row['split'] != planned[task] or name not in EXPECTED
                or seed not in inputs['seeds'] or row['sample_id'] != sample or identity in seen
                or row['mode'] != 'live' or row['run_signature'] != store.signature):
            raise ValueError('Invalid generation row identity: ' + sample)
        seen.add(identity)
        keys = row.get('stage_keys')
        if not isinstance(keys, list) or not keys or not re.fullmatch('[0-9a-f]{64}', str(keys[-1])):
            raise ValueError('Invalid final stage key: ' + sample)
        try:
            stage = store.cache(keys[-1])
        except StoreError as error:
            raise ValueError('Invalid final stage for ' + sample) from error
        role = 'revision' if EXPECTED[name][2] else 'writer'
        expected = {'task_id': task, 'branch': name, 'seed': seed, 'stage': role,
                    'mode': 'live', 'split': planned[task], 'status': row['generation_status'],
                    'finish_reason': row['finish_reason'], 'final_text': row['final_text'],
                    'text_sha256': row['text_sha256']}
        if (not stage or any(stage.get(k) != v for k, v in expected.items())
                or digest(row['final_text'].encode('utf-8')) != row['text_sha256']):
            raise ValueError('Final output differs from its terminal stage: ' + sample)

    # Materialize missing plan slots only in memory. They carry no scorable text.
    attempts = path / 'attempts.jsonl'
    started = {(e['task_id'], e['seed']) for e in read_jsonl(attempts)
               if e['event'] == 'attempt_started'} if attempts.exists() else set()
    for task, split in planned.items():
        for seed in inputs['seeds']:
            for name in EXPECTED:
                if (task, name, seed) not in seen:
                    status = 'missing_output' if (task, seed) in started else 'not_started'
                    rows.append({'task_id': task, 'split': split, 'seed': seed, 'condition': name,
                                 'sample_id': f'{task}:{name}:{seed}', 'generation_status': status,
                                 'finish_reason': None, 'final_text': ''})
    tasks = read_jsonl(ROOT / 'data/tasks.jsonl')
    humans = [{'sample_id': t['task_id'] + ':human', 'task_id': t['task_id'], 'split': t['split'],
               'condition': 'human', 'seed': None, 'label': 0, 'final_text': t['human_text'],
               'generation_status': 'human_reference'} for t in tasks]
    generated = [{**r, 'label': 1} for r in rows]
    return humans + generated, inputs['seeds']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--inspect-assets', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--generation-run', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    config = load_config()
    if args.list:
        print('\n'.join(registry(config)))
        return 0
    if args.inspect_assets:
        import json
        print(json.dumps([inspect_asset(config, key) for key in config['models']], ensure_ascii=False, indent=2))
        return 0
    if not args.execute or args.generation_run is None:
        parser.error('Scoring disabled without --execute and an explicit live generation run')
    path = args.generation_run.resolve()
    if not path.is_relative_to((ROOT / 'runs').resolve()) or path == (ROOT / 'runs').resolve():
        parser.error('Generation run must belong to AI Text Detection v3/runs')
    rows, seeds = load_generation_rows(path)
    config['detection']['device'] = args.device
    from native_backends import make_backend, load_view_tokenizer
    tokenizer = load_view_tokenizer(config)
    bundle = score_records(rows, config, tokenizer, make_backend, seeds=seeds, cache_dir=path / 'detection_cache',
                           generation_rows_verified=True)
    destination = path / 'scores.json'
    if destination.exists() and read_json(destination)['signature'] != bundle['signature']:
        raise ValueError('Refuse to overwrite incompatible detector scores')
    atomic_json(destination, bundle)
    print('Scored with ' + ', '.join(bundle['registry']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
