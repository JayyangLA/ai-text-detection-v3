"""Extend the three D-only cells with single-module V3 workflows."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
V3 = EXPERIMENT.parents[1]
D_ONLY = V3 / 'analysis/d_cross_domain'
sys.path.insert(0, str(V3 / 'source'))

from workflow import (RunStore, StageClient, atomic_json, build_messages, build_payload,
                      digest, load_protocol, read_json, read_jsonl, review_tools,
                      sanitized_passages, validate_plan)
from live_transport import HTTPTransport


def jobs():
    design = read_json(D_ONLY / 'design.json')
    assert digest((V3 / 'source/protocol.json').read_bytes()) == design['protocol_sha256']
    qwen, deepseek = design['models']
    cells = [('ASQA', deepseek), ('LFRQA', qwen), ('LFRQA', deepseek)]
    retrieval = {'ASQA': {x['task_id']: x['passages'] for x in
                          read_jsonl(V3 / 'data/retrieval.jsonl')}}
    lfrqa = EXPERIMENT / 'data/lfrqa_retrieval.json'
    if lfrqa.exists():
        frozen = read_json(lfrqa)
        assert set(frozen['passages']) == set(design['domain_ids']['LFRQA'])
        retrieval['LFRQA'] = frozen['passages']
    for i in range(20):
        for seed in design['seeds']:
            for domain, model in cells:
                task_id = design['domain_ids'][domain][i]
                task = dict(task_id=task_id, split='test', question=design['questions'][task_id])
                old_path = D_ONLY / 'responses' / f'{domain}_{model}_{task_id}_{seed}.json'
                archived = read_json(old_path)
                p = load_protocol()
                p['model']['id'] = model
                expected = build_payload(p, 'writer', seed,
                                         build_messages(p, 'writer', task['question'], []))
                assert archived['payload'] == expected and archived['response']['model'] == model
                draft = archived['response']['choices'][0]['message']['content']
                assert draft.strip() and archived['response']['choices'][0]['finish_reason'] == 'stop'
                for condition in sorted('SRM', key=lambda c: digest([domain, model, task_id, seed, c])):
                    if condition == 'R' and domain not in retrieval:
                        continue
                    passages = sanitized_passages(retrieval[domain][task_id]) if condition == 'R' else []
                    if condition == 'R':
                        assert len(passages) == 3
                    yield dict(domain=domain, model=model, task=task, seed=seed, condition=condition,
                               passages=passages, archived_draft=draft if condition == 'M' else None,
                               archived_source_sha256=digest(old_path.read_bytes()) if condition == 'M' else None)


def generate(job, offline=False, *, experiment=EXPERIMENT):
    protocol = load_protocol()
    model, task, seed, condition = (job[k] for k in ('model', 'task', 'seed', 'condition'))
    protocol['model']['id'] = model
    path = experiment / 'results/generation' / job['domain'] / model / condition / f"{task['task_id']}_{seed}"
    manifest = dict(mode='live', protocol_sha256=digest((V3 / 'source/protocol.json').read_bytes()),
                    workflow_sha256=digest((V3 / 'source/workflow.py').read_bytes()),
                    review_tools_sha256=digest((V3 / 'source/review_tools.py').read_bytes()), **job)
    transport = None if offline else HTTPTransport(protocol['model']['base_url'],
                                                   os.environ[protocol['model']['api_key_env']])
    references = job['passages']
    tools = review_tools(protocol)
    draft = job['archived_draft']
    with RunStore(path, manifest) as store:
        client = StageClient(protocol, store, transport, max_api_attempts=6, max_total_output_tokens=3072)
        if offline and not (path / 'output.json').exists():
            raise ValueError('Missing generated output')

        def stage(role, ancestors, **kwargs):
            messages = build_messages(protocol, role, task['question'], references, **kwargs)
            if offline:
                payload = build_payload(protocol, role, seed, messages)
                identity = dict(run_signature=store.signature, task_id=task['task_id'], split='test',
                                seed=seed, branch=condition, stage=role, request=payload,
                                parent_stage_keys=[p['stage_key'] for p in ancestors], blocked_reason=None)
                result = store.cache(digest(identity))
            else:
                result = client.stage(task, seed, condition, role, messages, ancestors)
            if not result or result['status'] != 'success':
                raise RuntimeError(f"{path}: {role} {result['status'] if result else 'missing'}")
            return result

        validation = None
        if condition in ('S', 'SR'):
            plan = stage('planner', [])
            validation = validate_plan(plan['final_text'], references, plan['finish_reason'])
            store.validation(plan, 'plan', validation)
            stages = [plan, stage('writer', [plan], plan=plan['final_text'])]
        elif condition in ('M', 'RM', 'SM'):
            review = stage('reviewer', [], draft=draft)
            validation = tools.validate_review(review['final_text'], draft, review['finish_reason'])
            store.validation(review, 'review', validation)
            stages = [review, stage('revision', [review], draft=draft,
                                    feedback=tools.revision_feedback(validation))]
        else:
            stages = [stage('writer', [])]
        final = stages[-1]
        output = dict(domain=job['domain'], model=model, task_id=task['task_id'], seed=seed,
                      condition=condition, final_text=final['final_text'], text_sha256=final['text_sha256'],
                      finish_reason=final['finish_reason'], validation=validation,
                      stage_keys=[s['stage_key'] for s in stages],
                      physical_attempts=sum(s['physical_attempts'] for s in stages),
                      usage=[s['usage'] for s in stages], retrieved_ids=[p['id'] for p in references],
                      archived_source_sha256=job['archived_source_sha256'])
        path = path / 'output.json'
        if path.exists():
            assert read_json(path) == output
        else:
            atomic_json(path, output)
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--domain', choices=['ASQA', 'LFRQA'])
    parser.add_argument('--condition', choices=['S', 'R', 'M'])
    args = parser.parse_args()
    planned = [j for j in jobs() if (not args.domain or j['domain'] == args.domain)
               and (not args.condition or j['condition'] == args.condition)][:args.limit]
    assert planned, 'No eligible jobs'
    print(f'{len(planned)} workflows queued', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = iter(planned)
        futures = {pool.submit(generate, j, args.verify) for j in
                   [next(pending, None) for _ in range(args.workers)] if j is not None}
        completed = 0
        while futures:
            future = next(as_completed(futures))
            futures.remove(future)
            future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(planned):
                print(f'{completed}/{len(planned)} workflows', flush=True)
            job = next(pending, None)
            if job is not None:
                futures.add(pool.submit(generate, job, args.verify))


if __name__ == '__main__':
    main()
