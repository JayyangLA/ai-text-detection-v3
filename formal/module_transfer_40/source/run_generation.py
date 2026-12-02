"""Generate the added question blocks. The M branch uses the same block's D."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from itertools import product

from prepare import B3, EXPANSION, digest, read_json, sanitized_passages
from generate import generate


def run_block(block, conditions, evidence, verify):
    domain, model, task_id, question, seed = block
    task = dict(task_id=task_id, question=question, split='test')
    base = dict(domain=domain, model=model, task=task, seed=seed)
    run = partial(generate, offline=verify, experiment=EXPANSION)
    draft = None
    if 'D' in conditions:
        draft = run(dict(**base, condition='D', passages=[], archived_draft=None,
                         archived_source_sha256=None))
    order = sorted(set(conditions) - {'D'}, key=lambda c: digest([domain, model, task_id, seed, c]))
    for condition in order:
        references = sanitized_passages(evidence[domain][task_id]) if condition == 'R' else []
        if condition == 'R':
            assert len(references) == 3
        if condition == 'M':
            assert draft and digest(draft['final_text'].encode('utf8')) == draft['text_sha256']
        run(dict(**base, condition=condition, passages=references,
                 archived_draft=draft['final_text'] if condition == 'M' else None,
                 archived_source_sha256=digest(draft) if condition == 'M' else None))
    return len(conditions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('early', 'late', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    design = read_json(EXPANSION / 'data/design.json')
    assert digest((B3 / 'source/protocol.json').read_bytes()) == design['protocol_sha256']
    evidence = {'ASQA': design['asqa_retrieval']}
    if args.mode != 'early':
        frozen = read_json(EXPANSION / 'data/lfrqa_retrieval.json')
        assert frozen['questions_sha256'] == digest(design['questions']['LFRQA'])
        evidence['LFRQA'] = frozen['passages']
    jobs = []
    domains = ('LFRQA',) if args.mode == 'late' else ('ASQA', 'LFRQA')
    for i, seed, model, domain in product(range(20), design['seeds'], design['models'], domains):
        task_id = design['new_ids'][domain][i]
        question = design['questions'][domain][task_id]
        conditions = 'R' if args.mode == 'late' else (
            'DSM' if args.mode == 'early' and domain == 'LFRQA' else 'DSRM')
        jobs.append(((domain, model, task_id, question, seed), conditions))
    total = sum(len(c) for _, c in jobs)
    print(f'{total} answers queued', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        remaining = iter(jobs)
        pending = set()
        completed = 0

        def enqueue():
            job = next(remaining, None)
            if job:
                pending.add(pool.submit(run_block, *job, evidence=evidence, verify=args.verify))

        for _ in range(args.workers):
            enqueue()
        while pending:
            future = next(as_completed(pending))
            pending.remove(future)
            count = future.result()
            if completed // 40 < (completed + count) // 40 or completed + count == total:
                print(f'{completed + count}/{total} answers complete', flush=True)
            completed += count
            enqueue()


if __name__ == '__main__':
    main()
