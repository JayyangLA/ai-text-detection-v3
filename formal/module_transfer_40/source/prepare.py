"""Continue both frozen test-pool hash orders without using detector scores."""
import hashlib
from pathlib import Path
import sys

EXPANSION = Path(__file__).resolve().parents[1]
TRANSFER = EXPANSION.parent / 'module_transfer'
sys.path.insert(0, str(TRANSFER / 'source'))
from generate import V3, D_ONLY, atomic_json, digest, read_json, read_jsonl, sanitized_passages


def main():
    archive = read_json(D_ONLY / 'design.json')
    asqa = {r['task_id']: r['question'] for r in read_jsonl(V3 / 'data/tasks.jsonl')
            if r['split'] == 'test'}
    tech = {r['qid']: r['question'] for r in read_jsonl(D_ONLY / 'technology.jsonl')
            if r['qid'] in archive['tech_test']}
    pools = {'ASQA': asqa, 'LFRQA': tech}
    prefixes = {'ASQA': 'B3-test20|20261119', 'LFRQA': 'B3-D4-tech-generate-v1'}
    excluded = {'ASQA': '-1016371113458139968', 'LFRQA': 'technology-forum-test-1069'}
    selection = {}
    for domain, pool in pools.items():
        assert len(pool) == 100
        ids = sorted(set(pool) - {excluded[domain]},
                     key=lambda i: hashlib.sha256(f'{prefixes[domain]}|{i}'.encode()).hexdigest())
        assert ids[:20] == archive['domain_ids'][domain]
        selection[domain] = ids[20:40]
    references = {r['task_id']: sanitized_passages(r['passages'])
                  for r in read_jsonl(V3 / 'data/retrieval.jsonl') if r['task_id'] in selection['ASQA']}
    assert set(references) == set(selection['ASQA']) and all(len(v) == 3 for v in references.values())
    manifest = dict(original_ids=archive['domain_ids'], new_ids=selection, models=archive['models'],
                    seeds=archive['seeds'], hash_prefix=prefixes, excluded_ids=excluded,
                    protocol_sha256=archive['protocol_sha256'],
                    questions={domain: {i: pools[domain][i] for i in ids} for domain, ids in selection.items()},
                    asqa_retrieval=references, conditions=['D', 'S', 'R', 'M'],
                    bootstrap_replicates=10000, bootstrap_seed=20261127,
                    primary_detector='desklib', human_pool='frozen earlier 100 calibration and 100 test per domain',
                    cohorts=['combined40', 'original20', 'new20'])
    path = EXPANSION / 'data/design.json'
    if path.exists():
        assert read_json(path) == manifest
    else:
        atomic_json(path, manifest)
    print('Frozen 20 new questions per domain', digest(manifest), flush=True)


if __name__ == '__main__':
    main()
