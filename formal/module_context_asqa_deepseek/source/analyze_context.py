"""Compute conditional module advantages and paired changes across backgrounds."""
import csv
import math
import sys
from collections import Counter, defaultdict

import numpy as np

from run_context import CONTEXT, EXPANDED, TRANSFER, digest, read_json, atomic_json
from compare import intervals, key
from report import table, formatted
from analysis import auc, cutoff

sys.path.append(str(EXPANDED / 'source'))
from analyze import resampling

CONDITIONS = ('D', 'S', 'R', 'M', 'RM', 'SM', 'SR')
METRICS = ('auroc', 'fnr')


def assemble(inputs, detector='desklib'):
    from generate import D_ONLY

    ids, model = inputs['ids'], inputs['model']
    stored = read_json(D_ONLY / 'scores.json')['rows']
    archive = read_json(EXPANDED / 'results/comparison.json')['results'][detector]
    ai, humans = {}, defaultdict(dict)

    def add(k, score):
        if k in ai or not math.isfinite(score):
            raise ValueError(f'Duplicate ID or nonfinite {detector} score {k}')
        ai[k] = archive['sign'] * score

    for row in stored:
        if row['domain'] != 'ASQA':
            continue
        if row['model'] == 'human':
            assert row['task_id'] not in humans[row['split']]
            humans[row['split']][row['task_id']] = archive['sign'] * row['scores'][detector]
        elif row['model'] == model and row['task_id'] in ids:
            add(key(dict(row, condition='D')), row['scores'][detector])
    for experiment in (TRANSFER, EXPANDED):
        for row in read_json(experiment / 'results/scores' / f'{detector}.json')['rows']:
            if row['domain'] == 'ASQA' and row['model'] == model and row['task_id'] in ids:
                add(key(row), row['score'])
    assert len(ai) == 320
    generated, usage, quality = {}, Counter(), defaultdict(Counter)
    for path in (CONTEXT / 'results/generation').glob('*/*/*/*/output.json'):
        row = read_json(path)
        k = key(row)
        assert k not in generated and row['text_sha256'] == digest(row['final_text'].encode('utf8'))
        assert len(row['stage_keys']) == len(row['usage']) == 2
        condition = row['condition']
        references = inputs['passages'][row['task_id']] if 'R' in condition else []
        assert row['retrieved_ids'] == [p['id'] for p in references]
        archived = inputs['draft_sources'][f"{row['task_id']}:{row['seed']}:{condition[0]}"] if 'M' in condition else None
        assert row['archived_source_sha256'] == (archived['source_sha256'] if archived else None)
        generated[k] = row['text_sha256']
        usage.update(answers=1, calls=row['physical_attempts'],
                     input=sum(u['prompt_tokens'] for u in row['usage']),
                     output=sum(u['completion_tokens'] for u in row['usage']))
        quality[condition].update({f"finish_{row['finish_reason']}": 1,
                                  f"structure_{row['validation']['parse_status']}": 1})
    expected = {('ASQA', model, i, seed, c) for i in ids for seed in inputs['seeds'] for c in inputs['conditions']}
    assert len(generated) == 240 and generated.keys() == expected
    seen = set()
    for row in read_json(CONTEXT / 'results/scores' / f'{detector}.json')['rows']:
        k = key(row)
        assert generated[k] == row['text_sha256']
        seen.add(k)
        add(k, row['score'])
    assert seen == expected and len(ai) == 560
    return ai, humans, archive, usage, quality


def compute(values, human, t, seed, reps, definitions):
    paired = len(values[0])
    qw, hw = resampling(len(human), paired, reps, np.random.default_rng(seed))
    ranks = (values[..., None] > human).astype(float) + 0.5 * (values[..., None] == human)
    pairs = ranks.mean(axis=2)
    misses = values <= t
    aurocs = pairs.mean(axis=(1, 2))
    fnrs = misses.mean(axis=(1, 2))
    auc_draws = np.stack([((qw @ matrix) * hw).sum(axis=1) for matrix in pairs], axis=-1)
    fnr_draws = qw @ misses.mean(axis=2).T
    assert all(math.isclose(auc(human.tolist(), scores.ravel().tolist()), observed)
               for scores, observed in zip(values, aurocs))

    def advantage(a, f, pair):
        target, control = (CONDITIONS.index(c) for c in pair)
        return np.stack([a[..., control] - a[..., target], f[..., target] - f[..., control]], axis=-1)

    effects = {}
    for name, spec in definitions.items():
        point = {state: advantage(aurocs, fnrs, spec[state]) for state in ('off', 'on')}
        draws = {state: advantage(auc_draws, fnr_draws, spec[state]) for state in ('off', 'on')}
        effects[name] = {**spec, 'off_effect': dict(zip(METRICS, intervals(point['off'], draws['off']))),
                         'on_effect': dict(zip(METRICS, intervals(point['on'], draws['on']))),
                         'change': dict(zip(METRICS, intervals(point['on'] - point['off'], draws['on'] - draws['off'])))}
    return effects, {c: dict(auroc=float(a), fnr=float(f), misses=int(m.sum()), n=m.size)
                     for c, a, f, m in zip(CONDITIONS, aurocs, fnrs, misses)}


def direction(effect):
    lo, hi = effect['ci95']
    return '高于零' if lo > 0 else '低于零' if hi < 0 else '包含零'


def report(result):
    rows = []
    for c, z in result['effects'].items():
        for metric in METRICS:
            pair = 'R 对 S' if c == 'R_vs_S' else 'R 对 M'
            rows.append([pair, 'AUROC 降幅' if metric == 'auroc' else 'FNR 增幅',
                         ' 对 '.join(z['off']), formatted(z['off_effect'][metric]),
                         ' 对 '.join(z['on']), formatted(z['on_effect'][metric]),
                         formatted(z['change'][metric]), direction(z['change'][metric])])
    parts = ['# ASQA × DeepSeek 的双模块配对实验',
             f"沿用 40 题与 seed 1729、2718，复用 D、S、R、M 共 320 份。只新增 RM、SM、SR 共 "
             f"{result['usage']['answers']} 份、{result['usage']['calls']} 次生成请求。"
             'RM 与 SM 分别使用已归档的 R 和 S 全文作初稿。SR 在同题冻结证据下执行 Plan→Write。'
             ' [冻结清单](../data/design.json)',
             '## Desklib 的条件优势及其变化',
             '差值以百分点计。正值代表前一组的 AUROC 更低或 FNR 更高。'
             '优势变化取开启后的优势减关闭时的优势，正值代表 R 的相对优势增大。'
             '各变化区间由同一轮 bootstrap 内的差值直接计算。',
             table(['比较', '指标', '关闭时', '差值及 95% 区间', '开启后', '差值及 95% 区间',
                    '优势变化及 95% 区间', '变化区间'], rows),
             '## 绝对指标',
             table(['条件', 'AUROC', 'FNR 漏检数'],
                   [[c, f"{v['auroc']:.5f}", f"{v['misses']}/{v['n']}"] for c, v in result['conditions'].items()]),
             f"使用前至多 128 个 GPT-2 token、本域固定 100 份测试人答及冻结的 Desklib 阈值 "
             f"{result['threshold']:.6f}，实际测试 FPR 为 {result['test_fp']}/100。"
             '按题配对重抽 10,000 次，同题的两个 seed、所有条件及对应人答成簇，其余 60 份人答单独重抽。'
             '区间为逐项百分位区间。关闭状态四个区间已从现有分数重算并与 40 题归档逐项核对。',
             ' [完整指标、区间和生成质检](../results/comparison.json) · [配对差值 TSV](../results/paired_differences.tsv)']
    dest = CONTEXT / 'deliverables/REPORT_ZH.md'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text('\n\n'.join(parts) + '\n', encoding='utf8')


def measure(detector='desklib'):
    inputs = read_json(CONTEXT / 'data/design.json')
    ai, humans, archive, usage, quality = assemble(inputs, detector)
    ids = inputs['ids']
    test, calibration = humans['test'], humans['calibration']
    assert len(test) == len(calibration) == 100 and not (test.keys() & calibration.keys())
    h = np.array([test[i] for i in ids] + [s for i, s in test.items() if i not in ids])
    operating = archive['domain_operating_points']['ASQA']
    t = operating['threshold']
    assert math.isclose(cutoff(list(calibration.values()), .05), t, abs_tol=1e-6)
    assert int((h > t).sum()) == operating['test_fp']
    model = inputs['model']
    values = np.array([[[ai['ASQA', model, i, seed, c] for seed in inputs['seeds']]
                        for i in ids] for c in CONDITIONS])
    reps = inputs['bootstrap_replicates']
    effects, conditions = compute(values, h, t, inputs['bootstrap_seed'], reps, inputs['contrasts'])
    baseline = archive['combined40'][f'ASQA/{model}']
    for c, metrics in baseline['conditions'].items():
        assert all(math.isclose(v, conditions[c][name]) for name, v in metrics.items())
    for i, (comparison, metric) in enumerate((c, m) for m in METRICS for c in inputs['contrasts']):
        actual, expected = effects[comparison]['off_effect'][metric], baseline['advantage'][i]
        assert math.isclose(actual['estimate'], expected['estimate'], abs_tol=1e-12)
        np.testing.assert_allclose(actual['ci95'], expected['ci95'], atol=1e-12)
    return dict(effects=effects, conditions=conditions, threshold=t, test_fp=operating['test_fp'],
                bootstrap_replicates=reps, bootstrap_seed=inputs['bootstrap_seed'],
                usage=usage, generation_quality=quality, design_sha256=digest(inputs))


def main():
    result = measure()
    root = CONTEXT / 'results'
    atomic_json(root / 'comparison.json', result)
    with (root / 'paired_differences.tsv').open('w', encoding='utf8', newline='') as fh:
        writer = csv.writer(fh, delimiter='\t')
        writer.writerow(['comparison', 'metric', 'background', 'contrast', 'estimate', 'lower95', 'upper95'])
        for k, z in result['effects'].items():
            for metric in METRICS:
                for c in ('off_effect', 'on_effect', 'change'):
                    x = z[c][metric]
                    writer.writerow([k, metric, z['background'], c, x['estimate'], *x['ci95']])
    report(result)
    print('Verified the four archived baseline contrasts and computed all paired changes.', flush=True)


if __name__ == '__main__':
    main()
