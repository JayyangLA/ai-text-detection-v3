"""Reuse the three completed workflow conditions across the five secondary detectors."""
import argparse
import csv

from analyze_context import CONTEXT, METRICS, atomic_json, direction, formatted, measure, read_json, table

DETECTORS = {'mage': 'MAGE', 'superannotate': 'SuperAnnotate', 'fast_gpt2': 'Fast-GPT2',
             'roberta': 'RoBERTa', 'radar': 'RADAR'}
METRIC_LABELS = {'auroc': 'AUROC 降幅', 'fnr': 'FNR 增幅'}
COMPARISON_LABELS = {'R_vs_S': 'R 对 S（开启 M）', 'R_vs_M': 'R 对 M（开启 S）'}
STATES = ('off_effect', 'on_effect', 'change')


def report(results, desklib):
    path = CONTEXT / 'deliverables/ADDITIONAL_DETECTORS_ZH.md'
    sections = ['# ASQA × DeepSeek 双模块实验的其余五检测器',
                '复用原 40 题的双 seed 1729、2718 和 240 份 RM、SM、SR 终稿。'
                '本轮新增五个检测器的本地评分。沿用原 100 份测试人答、冻结阈值和分数方向。'
                '按题配对 bootstrap 10,000 次，同题两 seed、所有条件与对应人答成簇。'
                ' [Desklib 主报告](REPORT_ZH.md)',
                '下表以百分点计。正值表示 R 让 AUROC 降得更多或让 FNR 升得更多。'
                '优势变化为开启后减关闭前，区间用同一轮重抽直接计算。']
    agreement = []
    for name, r in results.items():
        title = DETECTORS[name]
        rows = []
        for pair, measures in r['effects'].items():
            for m in METRICS:
                rows.append([COMPARISON_LABELS[pair], METRIC_LABELS[m]] +
                            [formatted(measures[state][m]) for state in STATES])
                for state, label in [('on_effect', '开启后优势'), ('change', '优势变化')]:
                    found = direction(measures[state][m])
                    expected = direction(desklib['effects'][pair][state][m])
                    if found == expected and found != '包含零':
                        agreement.append([title, COMPARISON_LABELS[pair], METRIC_LABELS[m], label, found])
        sections.extend([f'## {title}',
                         table(['比较', '指标', '关闭前［95% 区间］', '开启后［95% 区间］',
                                '优势变化［95% 区间］'], rows),
                         '各组原始 AUROC 和漏检数如下。',
                         table(['组别', 'AUROC', '漏检数'],
                               [[c, f"{x['auroc']:.5f}", f"{x['misses']}/{x['n']}"]
                                for c, x in r['conditions'].items()]),
                         f"ASQA 冻结阈值 {r['threshold']:.7f}，测试 FPR {r['test_fp']}/100。"])
    sections.extend(['## 与 Desklib 共同支持的比较',
                     '只列出同一指标、同一对比的两个区间都排除零且方向相同的结果。',
                     table(['检测器', '比较', '指标', '口径', '区间位置'], agreement) if agreement else '无。',
                     '[完整统计 JSON](../results/additional_comparison.json) · '
                     '[五检测器差值 TSV](../results/additional_paired_differences.tsv)'])
    path.write_text('\n\n'.join(sections) + '\n', encoding='utf8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('detectors', nargs='*')
    args = parser.parse_args()
    names = args.detectors or DETECTORS
    if set(names) - DETECTORS.keys():
        parser.error('Unknown detector')
    results = {name: measure(name) for name in names}
    primary = read_json(CONTEXT / 'results/comparison.json')
    for r in results.values():
        assert r['design_sha256'] == primary['design_sha256']
        assert r['usage'] == primary['usage'] and r['generation_quality'] == primary['generation_quality']
    for name, r in results.items():
        print(DETECTORS[name])
        for pair, z in r['effects'].items():
            for m in METRICS:
                print(pair, m, *(formatted(z[s][m]) for s in STATES))
    if args.detectors:
        return
    root = CONTEXT / 'results'
    atomic_json(root / 'additional_comparison.json', dict(results=results))
    with (root / 'additional_paired_differences.tsv').open('w', encoding='utf8', newline='') as fh:
        writer = csv.writer(fh, delimiter='\t')
        writer.writerow(['detector', 'comparison', 'metric', 'background', 'contrast',
                         'estimate', 'lower95', 'upper95'])
        for name, r in results.items():
            for pair, z in r['effects'].items():
                for m in METRICS:
                    for state in STATES:
                        e = z[state][m]
                        writer.writerow([name, pair, m, z['background'], state, e['estimate'], *e['ci95']])
    report(results, primary)


if __name__ == '__main__':
    main()
