"""Render a Desklib-first report and all available detector contrasts."""
import csv

from prepare import EXPANSION, read_json
from report import LABELS, EFFECT_LABELS, DETECTORS, table, formatted, pp


def direction(value):
    if abs(value) < 1e-12:
        return 0
    return 1 if value > 0 else -1


def supports(effect):
    return effect['ci95'][0] > 0


def main():
    design = read_json(EXPANSION / 'data/design.json')
    root = EXPANSION / 'results'
    bundle = read_json(root / 'comparison.json')
    desklib = bundle['results']['desklib']
    keys = list(desklib['combined40'])
    usages = bundle['usage']
    calls = sum(v['calls'] for v in usages.values())
    data = read_json(EXPANSION / 'data/lfrqa_retrieval.json')
    conclusions = [label for label, key in zip(LABELS, keys)
                   if desklib['combined40'][key]['supports_R_over_S_and_M']]
    lead = ('在合并 40 题上，满足联合判据的格为' + '、'.join(conclusions) + '。'
            if conclusions else '在合并 40 题上，四格均未达到 R 同时强于 S 和 M 的联合判据。')
    sections = ['# B3 四格扩至 40 题', lead,
                f'四格复用原 640 份终稿与分数。各域沿用原题池和哈希顺序，取第 21–40 题供两个模型作答，'
                f'仅生成新题的 D、S、R、M，新增 640 份终稿与 {calls} 次生成请求。'
                '两个生成 seed 为 1729、2718。'
                ' [冻结题单](../data/design.json) · [原 20 题结果](../../module_transfer/deliverables/REPORT_ZH.md)',
                '主视图为前至多 128 个 GPT-2 token。每域沿用原 100 份测试人答和冻结阈值。'
                '合并和新增两套分析分别按题配对 bootstrap 10,000 次。同题人答、两模型、两 seed 和四条件一起重抽，'
                '其余测试人答单独重抽。新增 20 题的生成样本与原 20 题互斥，两批 AUROC 共用测试人答参照。',
                '以下差值单位为百分点。AUROC 差为 AUROC(S 或 M) − AUROC(R)，'
                'FNR 差为 FNR(R) − FNR(S 或 M)，正值表示 R 干扰更强。'
                '联合判据要求 R 相对 D 的两个点估计均向干扰方向，且四项配对差值的 95% 区间下限均大于零。']
    for cohort, title in [('combined40', '合并 40 题'), ('new20', '仅新增 20 题'), ('original20', '原 20 题')]:
        sections.extend([f'## {title}',
                         table(['组合'] + EFFECT_LABELS,
                               [[label] + [formatted(e) for e in desklib[cohort][key]['advantage']]
                                for label, key in zip(LABELS, keys)])])
    rows = []
    for label, key in zip(LABELS, keys):
        old = desklib['original20'][key]['advantage']
        new = desklib['new20'][key]['advantage']
        same = sum(direction(a['estimate']) != 0 and direction(a['estimate']) == direction(b['estimate'])
                   for a, b in zip(old, new))
        reproduced = [label for label, a, b in zip(EFFECT_LABELS, old, new) if supports(a) and supports(b)]
        fresh = [label for label, a, b in zip(EFFECT_LABELS, old, new) if not supports(a) and supports(b)]
        rows.append([label, f'{same}/4', '、'.join(reproduced) or '无', '、'.join(fresh) or '无'])
    sections.extend(['## 新题复现',
                     table(['组合', '点估计同向', '两批区间下限均高于零', '仅新增题区间下限高于零'], rows),
                     '## 各条件绝对指标与 R 相对 D',
                     '每格列 AUROC、漏检数和分母。右两列为 R 相对 D 的 AUROC 降幅、FNR 增幅，单位为百分点。'])
    for cohort, title in [('combined40', '合并 40 题'), ('new20', '新增 20 题')]:
        rows = []
        for label, key in zip(LABELS, keys):
            c = desklib[cohort][key]
            rows.append([label] + [f"{v['auroc']:.5f}，{v['misses']}/{v['n']}"
                                  for v in c['conditions'].values()] +
                        [pp(c['R_versus_D'][x]) for x in ('auroc_reduction', 'fnr_increase')])
        sections.extend([f'### {title}', table(['组合', 'D', 'S', 'R', 'M', 'AUROC 降幅', 'FNR 增幅'], rows)])
    quality = bundle['generation_quality']
    nonstandard = [f"{cell} 的 {k} 共 {n} 份" for cell, group in quality.items() for k, n in group.items()
                   if k not in ('finish_stop', 'structure_valid')]
    sections.extend(['## 评分与产物',
                     'Desklib 的冻结测试 FPR 各为 ' +
                     '、'.join(f"{domain} {rule['test_fp']}/{rule['test_n']}"
                              for domain, rule in desklib['domain_operating_points'].items()) + '。',
                     f"新题的 ASQA 证据沿用归档，LFRQA 复用原 LoTTE 技术域库的 {data['documents']:,} 份文档"
                     '和同一 BM25 规则，重新冻结新题 top‑3。 [新题检索证据](../data/lfrqa_retrieval.json)',
                     ('生成检查记录为' + '、'.join(nonstandard) + '。按原工作流保留终稿。'
                      if nonstandard else '新终稿全部正常结束，已校验的中间输出均通过结构检查。'),
                     ' [各条件与区间 JSON](../results/comparison.json) · '
                     '[配对差值 TSV](../results/paired_differences.tsv)'])
    with (root / 'paired_differences.tsv').open('w', encoding='utf8', newline='') as fh:
        writer = csv.writer(fh, delimiter='\t')
        writer.writerow(['detector', 'cohort', 'cell', 'contrast', 'estimate', 'ci95_low', 'ci95_high'])
        for name, result in bundle['results'].items():
            for cohort in ('original20', 'new20', 'combined40'):
                for key, cell in result[cohort].items():
                    for effect, value in zip(bundle['effect_order'], cell['advantage']):
                        writer.writerow([DETECTORS[name], cohort, key, effect,
                                         value['estimate'], *value['ci95']])
    dest = EXPANSION / 'deliverables/REPORT_ZH.md'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text('\n\n'.join(sections) + '\n', encoding='utf8')
    print(lead)


if __name__ == '__main__':
    main()
