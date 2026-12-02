"""Future opt-in generation entry. Offline verification never invokes generation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from workflow import SOURCE, execute, load_protocol, read_json, read_jsonl


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Explicit task IDs, seeds and resource caps')
    parser.add_argument('--output', type=Path, help='Dedicated NEW live run directory')
    parser.add_argument('--execute', action='store_true', help='Explicitly enable paid requests; absent by default')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Execution disabled. Use verify_offline.py for the authorized no-API checks.')
    if args.manifest is None or args.output is None:
        parser.error('An explicit manifest and output directory are required')
    manifest = read_json(args.manifest)
    if manifest.get('mode') != 'live' or manifest.get('split') not in ['dev', 'test']:
        parser.error('Manifest must explicitly select live mode and dev/test split')
    ids, seeds = manifest.get('task_ids'), manifest.get('seeds')
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        parser.error('Manifest must contain a nonempty list of unique task IDs')
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error('Manifest must contain unique integer seeds')
    for cap in ['max_api_attempts', 'max_total_output_tokens']:
        if type(manifest.get(cap)) is not int or manifest[cap] <= 0:
            parser.error('Positive explicit resource caps are required')
    protocol = load_protocol()
    base = Path(protocol['baseline_root'])
    # Do not let the new entry overwrite a baseline experiment or document directory.
    output = args.output.resolve()
    allowed = (SOURCE.parent / 'runs').resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        parser.error('Live output must be a dedicated subdirectory of this route/runs')
    all_tasks = {t['task_id']: t for t in read_jsonl(base / 'data/tasks.jsonl')}
    if any(i not in all_tasks or all_tasks[i]['split'] != manifest['split'] for i in ids):
        parser.error('Task IDs do not match the selected split')
    if manifest['split'] == 'test' and '-1016371113458139968' in ids:
        parser.error('The demonstration question is excluded from measurement')
    tasks = [all_tasks[i] for i in ids]
    retrievals = {r['task_id']: r for r in read_jsonl(base / 'data/retrieval.jsonl')}
    # No environment credential is read, and no HTTP adapter is imported, before all guards above.
    from live_transport import HTTPTransport
    key = os.environ.get(protocol['model']['api_key_env'], '').strip()
    transport = HTTPTransport(protocol['model']['base_url'], key)
    _, summary = execute(protocol, tasks, retrievals, seeds, output, transport, mode='live',
                         max_api_attempts=manifest['max_api_attempts'],
                         max_total_output_tokens=manifest['max_total_output_tokens'])
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if summary['abort_reason'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
