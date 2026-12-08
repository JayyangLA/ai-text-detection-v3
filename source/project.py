"""AI Text Detection v3 paths and its single detector registry; no ML imports."""
from __future__ import annotations
import copy
import hashlib
import json
import re
from pathlib import Path
from workflow import atomic_json, digest, read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value, root=ROOT):
    return Path(str(value).replace('${ROUTE}', str(root)).replace('${PROJECT}', str(root.parent))
                .replace('${USER_HOME}', str(Path.home()))).resolve()


def load_config(path=None):
    config = read_json(path or ROOT / 'config.json')
    registry(config)
    return config


def registry(config):
    result = {}
    for item in config['detectors']:
        if not re.fullmatch(r'[a-z][a-z0-9_]*', item['id']):
            raise ValueError('Detector IDs must be safe lowercase identifiers')
        if item['id'] in result:
            raise ValueError('Duplicate detector ID')
        if item.get('enabled', True):
            if item['model_asset'] not in config['models']:
                raise ValueError('Unknown model asset')
            if item['official_sign'] != 1 or item['b21_frozen_sign'] not in [-1, 1]:
                raise ValueError('Invalid fixed direction rule')
            result[item['id']] = copy.deepcopy(item)
    if not result:
        raise ValueError('Empty detector registry')
    return result


def generation_protocol():
    return read_json(ROOT / 'source/protocol.json')


def conditions():
    return [c['condition'] for c in generation_protocol()['conditions']]


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_asset(config, asset_id, *, full_hash=False):
    asset = config['models'][asset_id]
    directory = resolve_path(asset['path'])
    checked, missing = [], []
    for name, expected in asset['sha256'].items():
        path = directory / name
        if not path.is_file():
            missing.append(name)
        elif full_hash or path.suffix not in ['.bin', '.safetensors']:
            if file_sha(path) != expected:
                raise ValueError(f'Changed model asset: {asset_id}/{name}')
            checked.append(name)
    return {'asset': asset_id, 'path': str(directory), 'missing': missing, 'hash_checked': checked,
            'weight_hashes_checked': full_hash}


def code_hashes():
    paths = list((ROOT / 'source').rglob('*.py')) + list((ROOT / 'source/upstream').glob('*.json')) + [ROOT / 'config.json', ROOT / 'source/protocol.json']
    return {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(paths) if '__pycache__' not in p.parts}

