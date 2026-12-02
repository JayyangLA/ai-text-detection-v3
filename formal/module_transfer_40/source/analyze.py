"""Analyze the pooled 40-question and held-out 20-question blocks."""
import argparse
from collections import Counter, defaultdict
import math

import numpy as np

from prepare import B3, D_ONLY, EXPANSION, TRANSFER, digest, read_json, atomic_json
from compare import CONDITIONS, DOMAINS, advantage, intervals, key
from analysis import auc, cutoff


def resampling(n, paired_questions, replicates, rng):
    """Retain the two seeds, both models, all conditions and the paired human."""
    picked = rng.integers(0, paired_questions, (replicates, paired_questions))
    others = rng.integers(paired_questions, n, (replicates, n - paired_questions))
    draws = np.concatenate([picked, others], axis=1)
    questions = np.zeros((replicates, paired_questions))
    humans = np.zeros((replicates, n))
    index = np.arange(replicates)[:, None]
    np.add.at(questions, (index, picked), 1)
    np.add.at(humans, (index, draws), 1)
    return questions / paired_questions, humans / n


def calculate_cell(values, human, threshold, weights):
    qw, hw = weights
    a = values[..., None]
    pairs = (((a > human) + .5 * (a == human))).mean(axis=2)
    miss = values <= threshold
    auroc = pairs.mean(axis=(1, 2))
    fnr = miss.mean(axis=(1, 2))
    auc_draws = np.stack([((qw @ p) * hw).sum(axis=1) for p in pairs], axis=-1)
    fnr_draws = qw @ miss.mean(axis=2).T
    point, boot = advantage(auroc, fnr), advantage(auc_draws, fnr_draws)
    effects = intervals(point, boot)
    versus_d = dict(auroc_reduction=float(auroc[0] - auroc[2]), fnr_increase=float(fnr[2] - fnr[0]))
    assert all(math.isclose(x, auc(human.tolist(), v.ravel().tolist())) for x, v in zip(auroc, values))
    return dict(conditions={c: dict(auroc=float(u), fnr=float(f), misses=int(m.sum()), n=m.size)
                            for c, u, f, m in zip(CONDITIONS, auroc, fnr, miss)},
                advantage=effects, R_versus_D=versus_d,
                supports_R_over_S_and_M=all(x > 0 for x in versus_d.values())
                and all(x['ci95'][0] > 0 for x in effects))


def archived_scores(name, b3, mage, baseline, sign, qwen):
    ai, humans = {}, defaultdict(dict)
    for row in baseline:
        if row['model'] == 'human':
            humans[row['domain'], row['split']][row['task_id']] = sign * row['scores'][name]
        else:
            ai[key(dict(row, condition='D'))] = sign * row['scores'][name]
    for row in b3['rows']:
        if row['label'] == 1 and row['split'] == 'test' and row['condition'] in ('P', 'R', 'M'):
            k = key(dict(row, domain='ASQA', model=qwen, condition='S' if row['condition'] == 'P'
                         else row['condition']))
            primary = row['views']['primary']
            raw = (mage['predictions'][primary['text_sha256']]['machine_probability']
                   if name == 'mage' else primary['scores'][name])
            assert k not in ai
            ai[k] = sign * raw
    for row in read_json(TRANSFER / 'results/scores' / f'{name}.json')['rows']:
        k = key(row)
        assert k not in ai
        ai[k] = sign * row['score']
    assert len(ai) == 640
    return ai, humans


def validate_generation(design):
    generated = {}
    usage, quality = defaultdict(Counter), defaultdict(Counter)
    root = EXPANSION / 'results/generation'
    for path in sorted(root.glob('*/*/*/*/output.json')):
        row = read_json(path)
        k = key(row)
        assert k not in generated and digest(row['final_text'].encode('utf8')) == row['text_sha256']
        generated[k] = row
        usage[row['model']].update(answers=1, calls=row['physical_attempts'],
                                   input=sum(u['prompt_tokens'] for u in row['usage']),
                                   output=sum(u['completion_tokens'] for u in row['usage']))
        qc = quality[f"{row['domain']}/{row['model']}/{row['condition']}"]
        qc.update({f"finish_{row['finish_reason']}": 1})
        if row['validation']:
            qc.update({f"structure_{row['validation']['parse_status']}": 1})
    expected = {(domain, model, i, seed, c) for domain in DOMAINS for model in design['models']
                for i in design['new_ids'][domain] for seed in design['seeds'] for c in CONDITIONS}
    assert len(expected) == 640 and set(generated) == expected
    lfrqa = read_json(EXPANSION / 'data/lfrqa_retrieval.json')['passages']
    for k, row in generated.items():
        domain, _, i, _, condition = k
        if condition == 'M':
            assert row['archived_source_sha256'] == digest(generated[(*k[:-1], 'D')])
        if condition == 'R':
            evidence = design['asqa_retrieval'] if domain == 'ASQA' else lfrqa
            assert row['retrieved_ids'] == [p['id'] for p in evidence[i]]
    return generated, usage, quality


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('detectors', nargs='*')
    args = parser.parse_args()
    design = read_json(EXPANSION / 'data/design.json')
    previous = read_json(TRANSFER / 'results/comparison.json')
    d_only = read_json(D_ONLY / 'scores.json')['rows']
    b3 = read_json(B3 / 'runs/test20_two_seeds/scores.json')
    mage = read_json(B3 / 'analysis/mage_test20/scores.json')
    assert mage['input_payload_sha256'] == b3['payload_sha256']
    generated, usage, quality = validate_generation(design)
    qwen = design['models'][0]
    cohorts = {'combined40': {d: design['original_ids'][d] + design['new_ids'][d] for d in DOMAINS},
               'new20': design['new_ids']}
    reps = design['bootstrap_replicates']
    rng = np.random.default_rng(design['bootstrap_seed'])
    weights = {(c, d): resampling(100, len(ids[d]), reps, rng) for c, ids in cohorts.items() for d in DOMAINS}
    results = {}
    for name in args.detectors or previous['results']:
        old = previous['results'][name]
        sign = old['sign']
        ai, humans = archived_scores(name, b3, mage, d_only, sign, qwen)
        seen = set()
        for row in read_json(EXPANSION / 'results/scores' / f'{name}.json')['rows']:
            k = key(row)
            assert k not in seen and k not in ai and generated[k]['text_sha256'] == row['text_sha256']
            assert math.isfinite(row['score'])
            seen.add(k)
            ai[k] = sign * row['score']
        assert seen == set(generated)
        results[name] = {'sign': sign, 'domain_operating_points': old['domain_operating_points'],
                         'original20': old['cells']}
        for cohort, ids in cohorts.items():
            cells = {}
            for domain, selected in ids.items():
                refs = humans[domain, 'test']
                cal = humans[domain, 'calibration']
                assert len(refs) == len(cal) == 100 and not (refs.keys() & cal.keys())
                h = np.array([refs[i] for i in selected] + [s for i, s in refs.items() if i not in selected])
                t = old['domain_operating_points'][domain]['threshold']
                assert math.isclose(cutoff(list(cal.values()), .05), t, abs_tol=1e-6)
                assert (h > t).sum() == old['domain_operating_points'][domain]['test_fp']
                for model in design['models']:
                    values = np.array([[[ai[domain, model, i, seed, c] for seed in design['seeds']]
                                        for i in selected] for c in CONDITIONS])
                    cell = f'{domain}/{model}'
                    cells[cell] = calculate_cell(values, h, t, weights[cohort, domain])
                    if cohort == 'combined40':
                        original = calculate_cell(values[:, :20], h, t,
                                                  (weights['new20', domain][0], weights['new20', domain][1]))
                        for found, expected in zip(original['advantage'], old['cells'][cell]['advantage']):
                            assert math.isclose(found['estimate'], expected['estimate'], abs_tol=1e-12)
            results[name][cohort] = cells
    atomic_json(EXPANSION / 'results/comparison.json',
                dict(results=results, bootstrap_replicates=reps, bootstrap_seed=design['bootstrap_seed'],
                     effect_order=previous['effect_order'], usage=usage, generation_quality=quality,
                     design_sha256=digest(design), reference_input_sha256=digest(previous)))
    print('Verified and compared', len(generated), 'new answers for', len(results), 'detectors', flush=True)


if __name__ == '__main__':
    main()
