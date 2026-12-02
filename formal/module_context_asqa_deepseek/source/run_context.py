"""Freeze inputs and fill only RM, SM and SR on the measured ASQA/DeepSeek block."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

CONTEXT = Path(__file__).resolve().parents[1]
EXPANDED = CONTEXT.parent / 'module_transfer_40'
TRANSFER = CONTEXT.parent / 'module_transfer'
sys.path.insert(0, str(TRANSFER / 'source'))

from generate import B3, atomic_json, digest, generate, read_json, read_jsonl, sanitized_passages

CONTRASTS = {
    'R_vs_S': {'off': ['R', 'S'], 'on': ['RM', 'SM'], 'background': 'M'},
    'R_vs_M': {'off': ['R', 'M'], 'on': ['SR', 'SM'], 'background': 'S'},
}


def freeze():
    base = read_json(EXPANDED / 'data/design.json')
    model = base['models'][1]
    assert model == 'deepseek-v4-flash-0731'
    assert digest((B3 / 'source/protocol.json').read_bytes()) == base['protocol_sha256']
    ids = base['original_ids']['ASQA'] + base['new_ids']['ASQA']
    assert len(set(ids)) == 40 and base['seeds'] == [1729, 2718]
    questions = {r['task_id']: r['question'] for r in read_jsonl(B3 / 'data/tasks.jsonl')
                 if r['split'] == 'test' and r['task_id'] in ids}
    passages = {r['task_id']: sanitized_passages(r['passages']) for r in read_jsonl(B3 / 'data/retrieval.jsonl')
                if r['task_id'] in ids}
    assert set(questions) == set(passages) == set(ids) and all(len(x) == 3 for x in passages.values())
    assert all(passages[i] == base['asqa_retrieval'][i] for i in base['new_ids']['ASQA'])
    draft_sources = {}
    for archive, subset in [(TRANSFER, base['original_ids']['ASQA']), (EXPANDED, base['new_ids']['ASQA'])]:
        scores = {(r['task_id'], r['seed'], r['condition']): r['text_sha256']
                  for r in read_json(archive / 'results/scores/desklib.json')['rows']
                  if r['domain'] == 'ASQA' and r['model'] == model and r['condition'] in ('R', 'S')}
        assert len(scores) == 80
        for i in subset:
            for seed in base['seeds']:
                for condition in ('R', 'S'):
                    path = archive / 'results/generation/ASQA' / model / condition / f'{i}_{seed}' / 'output.json'
                    row = read_json(path)
                    assert (row['task_id'], row['seed'], row['condition'], row['model']) == (i, seed, condition, model)
                    assert scores[i, seed, condition] == row['text_sha256'] == digest(row['final_text'].encode('utf8'))
                    assert row['retrieved_ids'] == ([r['id'] for r in passages[i]] if condition == 'R' else [])
                    draft_sources[f'{i}:{seed}:{condition}'] = dict(
                        path=path.relative_to(CONTEXT.parent).as_posix(), source_sha256=digest(path.read_bytes()),
                        text_sha256=row['text_sha256'])
    inputs = dict(domain='ASQA', model=model, ids=ids, seeds=base['seeds'], conditions=['RM', 'SM', 'SR'],
                  questions=questions, passages=passages, draft_sources=draft_sources, contrasts=CONTRASTS,
                  protocol_sha256=base['protocol_sha256'], baseline_design_sha256=digest(base),
                  bootstrap_replicates=10000, bootstrap_seed=20261127, primary_detector='desklib')
    path = CONTEXT / 'data/design.json'
    if path.exists():
        assert read_json(path) == inputs
    else:
        atomic_json(path, inputs)
    return inputs


def make_jobs(inputs):
    for i in inputs['ids']:
        task = dict(task_id=i, question=inputs['questions'][i], split='test')
        for seed in inputs['seeds']:
            for condition in sorted(inputs['conditions'], key=lambda c: digest([i, seed, c])):
                source, draft = None, None
                if condition in ('RM', 'SM'):
                    source = inputs['draft_sources'][f'{i}:{seed}:{condition[0]}']
                    path = CONTEXT.parent / source['path']
                    assert digest(path.read_bytes()) == source['source_sha256']
                    draft = read_json(path)['final_text']
                    assert digest(draft.encode('utf8')) == source['text_sha256']
                yield dict(domain='ASQA', model=inputs['model'], task=task, seed=seed, condition=condition,
                           passages=inputs['passages'][i] if 'R' in condition else [],
                           archived_draft=draft, archived_source_sha256=source['source_sha256'] if source else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=14)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    inputs = freeze()
    jobs = list(make_jobs(inputs))
    assert len(jobs) == 240
    print(f'Frozen {len(inputs["ids"])} questions, {len(jobs)} target answers', flush=True)
    if args.prepare:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        queue = iter(jobs)
        pending = set()

        def submit_next():
            job = next(queue, None)
            if job:
                pending.add(pool.submit(generate, job, args.verify, experiment=CONTEXT))

        for _ in range(args.workers):
            submit_next()
        count = 0
        while pending:
            future = next(as_completed(pending))
            pending.remove(future)
            future.result()
            count += 1
            if count % 20 == 0:
                print(f'{count}/240 complete', flush=True)
            submit_next()


if __name__ == '__main__':
    main()
