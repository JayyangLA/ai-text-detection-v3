"""Compute paired question bootstrap intervals through the frozen B3 operating points."""
import argparse
from collections import Counter, defaultdict
import math

import numpy as np

from generate import B3, D_ONLY, EXPERIMENT, atomic_json, read_json, digest
from analysis import auc, cutoff

CONDITIONS = ('D', 'S', 'R', 'M')
DOMAINS = ('ASQA', 'LFRQA')
N_BOOT = 10000
BOOT_SEED = 20261120


def key(row):
    return row['domain'], row['model'], row['task_id'], row['seed'], row['condition']


def advantage(auroc, fnr):
    return np.stack([auroc[..., 1] - auroc[..., 2], auroc[..., 3] - auroc[..., 2],
                     fnr[..., 2] - fnr[..., 1], fnr[..., 2] - fnr[..., 3]], axis=-1)


def intervals(point, draws):
    return [dict(estimate=float(p), ci95=ci.tolist())
            for p, ci in zip(point, np.quantile(draws.round(14), [.025, .975], axis=0).T)]


def resampling():
    rng = np.random.default_rng(BOOT_SEED)
    matrices = {}
    for domain in DOMAINS:
        q = rng.integers(0, 20, size=(N_BOOT, 20))
        unpaired = rng.integers(20, 100, size=(N_BOOT, 80))
        h = np.concatenate((q, unpaired), axis=1)
        q_weights = np.eye(20)[q].sum(axis=1) / 20
        h_weights = np.eye(100)[h].sum(axis=1) / 100
        matrices[domain] = q_weights, h_weights
    return matrices


def calculate(name, design, baseline, b3, mage, archived, scored, weights, sign, allow_partial):
    ai = {}
    humans = defaultdict(dict)
    qwen = design['models'][0]
    for row in archived:
        if row['model'] == 'human':
            group = row['domain'], row['split']
            assert row['task_id'] not in humans[group]
            humans[group][row['task_id']] = sign * row['scores'][name]
        else:
            k = key(dict(row, condition='D'))
            assert k not in ai
            ai[k] = sign * row['scores'][name]
    for row in b3['rows']:
        if row['label'] != 1 or row['split'] != 'test' or row['condition'] not in ('D', 'P', 'R', 'M'):
            continue
        condition = 'S' if row['condition'] == 'P' else row['condition']
        k = key(dict(row, domain='ASQA', model=qwen, condition=condition))
        view = row['views']['primary']
        value = (mage['predictions'][view['text_sha256']]['machine_probability']
                 if name == 'mage' else view['scores'][name])
        if condition == 'D':
            assert ai[k] == sign * value
        else:
            assert k not in ai
            ai[k] = sign * value
    assert len(ai) == 280
    for row in scored:
        k = key(row)
        assert k not in ai
        ai[k] = sign * row['score']

    cells, domain_stats, distributions = {}, {}, {}
    for domain in DOMAINS:
        question_ids = design['domain_ids'][domain]
        calibration = humans[domain, 'calibration']
        test = humans[domain, 'test']
        assert len(calibration) == len(test) == 100 and not (calibration.keys() & test.keys())
        t = baseline[domain][name]['threshold']
        assert math.isclose(cutoff(list(calibration.values()), .05), t, abs_tol=1e-6)
        human = np.array([test[i] for i in question_ids] +
                         [test[i] for i in test if i not in question_ids])
        fp = int((human > t).sum())
        assert baseline[domain][name]['test_fp'] == fp
        domain_stats[domain] = dict(threshold=t, test_fp=fp, test_n=100,
                                    calibration_fp=sum(s > t for s in calibration.values()))
        qw, hw = weights[domain]
        for model in design['models']:
            cell = f'{domain}/{model}'
            cell_stats, auc_draws, fnr_draws = {}, [], []
            for condition in CONDITIONS:
                expected = [(domain, model, i, seed, condition)
                            for i in question_ids for seed in design['seeds']]
                if not all(k in ai for k in expected):
                    assert allow_partial
                    cell_stats[condition] = dict(n_available=sum(k in ai for k in expected))
                    continue
                a = np.array([ai[k] for k in expected]).reshape(20, 2)
                relation = (a[:, :, None] > human).astype(float) + .5 * (a[:, :, None] == human)
                question_pairs = relation.mean(axis=1)
                misses = a <= t
                point = float(question_pairs.mean())
                assert math.isclose(point, auc(human.tolist(), a.ravel().tolist()))
                if condition == 'D':
                    archived_d = baseline[domain][name]['cells'][model]
                    assert math.isclose(point, archived_d['auroc']) and int((~misses).sum()) == archived_d['hits']
                cell_stats[condition] = dict(auroc=point, misses=int(misses.sum()),
                                             n=40, fnr=float(misses.mean()))
                auc_draws.append(((qw @ question_pairs) * hw).sum(axis=1))
                fnr_draws.append(qw @ misses.mean(axis=1))
            cells[cell] = dict(conditions=cell_stats)
            if len(auc_draws) != 4:
                continue
            auc_points = np.array([v['auroc'] for v in cell_stats.values()])
            fnr_points = np.array([v['fnr'] for v in cell_stats.values()])
            point = advantage(auc_points, fnr_points)
            draws = advantage(np.stack(auc_draws, axis=-1), np.stack(fnr_draws, axis=-1))
            distributions[cell] = (point, draws)
            d_deltas = {c: dict(auroc_reduction=float(auc_points[0] - auc_points[j]),
                                fnr_increase=float(fnr_points[j] - fnr_points[0]))
                        for j, c in enumerate(CONDITIONS[1:], 1)}
            effects = intervals(point, draws)
            r_baseline = all(v > 0 for v in d_deltas['R'].values())
            cells[cell].update(advantage=effects, versus_D=d_deltas,
                               supports_R_over_S_and_M=r_baseline and all(x['ci95'][0] > 0 for x in effects))
    anchor = f'ASQA/{qwen}'
    if name == 'desklib':
        assert np.allclose(distributions[anchor][0], [.07275, .062, .15, .15])
    comparisons = {}
    for cell, (point, draws) in distributions.items():
        if cell != anchor:
            p0, b0 = distributions[anchor]
            comparisons[cell] = intervals(point - p0, draws - b0)
    return dict(cells=cells, domain_operating_points=domain_stats,
                change_vs_anchor=comparisons, sign=sign)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    design = read_json(D_ONLY / 'design.json')
    archived = read_json(D_ONLY / 'scores.json')['rows']
    baseline = read_json(D_ONLY / 'results.json')['by_domain']
    b3 = read_json(B3 / 'runs/test20_two_seeds/scores.json')
    mage = read_json(B3 / 'analysis/mage_test20/scores.json')
    frozen = read_json(B3 / 'runs/test20_two_seeds/metrics.json')['comparisons']
    signs = {r['detector']: r['sign'] for r in frozen if
             (r['view'], r['direction_rule'], r['operating_point']) ==
             ('primary', 'b21_frozen_compatible', 'human_calibrated')}
    signs['mage'] = 1
    generated = {}
    usage = defaultdict(Counter)
    quality = defaultdict(Counter)
    generation = EXPERIMENT / 'results/generation'
    for f in sorted(generation.glob('*/*/*/*/output.json')):
        row = read_json(f)
        k = key(row)
        assert k not in generated and digest(row['final_text'].encode('utf8')) == row['text_sha256']
        generated[k] = row['text_sha256']
        usage[row['model']].update(workflows=1, physical_attempts=row['physical_attempts'],
                                   input=sum(u['prompt_tokens'] for u in row['usage']),
                                   output=sum(u['completion_tokens'] for u in row['usage']))
        qc = quality[f"{row['domain']}/{row['model']}/{row['condition']}"]
        qc.update({f"finish_{row['finish_reason']}": 1})
        if row['validation']:
            status = row['validation'].get('parse_status', row['validation'].get('status', 'unknown'))
            qc.update({f'validation_{status}': 1})
    if not args.partial:
        assert len(generated) == 360
        assert sum(v['physical_attempts'] for v in usage.values()) >= 600
    weights = resampling()
    results = {}
    expected_scores = EXPERIMENT / 'results/scores'
    for name, sign in signs.items():
        path = expected_scores / f'{name}.json'
        if not path.exists() and (args.partial or name != 'desklib'):
            if name != 'desklib':
                continue
        scored = read_json(path)['rows'] if path.exists() else []
        assert {key(r): r['text_sha256'] for r in scored} == generated or args.partial
        assert all(generated.get(key(r)) == r['text_sha256'] for r in scored)
        results[name] = calculate(name, design, baseline, b3, mage, archived, scored,
                                  weights, sign, args.partial)
    path = EXPERIMENT / 'results' / ('comparison_partial.json' if args.partial else 'comparison.json')
    atomic_json(path, dict(bootstrap_replicates=N_BOOT, bootstrap_seed=BOOT_SEED,
                           effect_order=['R_vs_S_AUROC', 'R_vs_M_AUROC', 'R_vs_S_FNR', 'R_vs_M_FNR'],
                           results=results, usage=usage, generation_quality=quality))
    for cell, result in results['desklib']['cells'].items():
        print(cell, result, flush=True)


if __name__ == '__main__':
    main()
