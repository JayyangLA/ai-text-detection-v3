"""Render the Desklib report and the complete six-detector comparison table."""
import csv

from generate import EXPERIMENT, D_ONLY, read_json, read_jsonl

LABELS = ['ASQA × Qwen', 'ASQA × DeepSeek', 'LFRQA × Qwen', 'LFRQA × DeepSeek']
CHANGES = ['参照', '只换生成器', '只换数据集', '两者都换']
EFFECT_LABELS = ['R 对 S 的 AUROC 降幅', 'R 对 M 的 AUROC 降幅',
                 'R 对 S 的 FNR 增幅', 'R 对 M 的 FNR 增幅']
DETECTORS = {'desklib': 'Desklib', 'mage': 'MAGE', 'superannotate': 'SuperAnnotate',
             'fast_gpt2': 'Fast-GPT2', 'roberta': 'RoBERTa', 'radar': 'RADAR'}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(row) + ' |' for row in rows])


def pp(value):
    return f'{100 * value:+.3f}'


def formatted(effect):
    lo, hi = effect['ci95']
    return f"{pp(effect['estimate'])} [{pp(lo)}, {pp(hi)}]"


def main():
    results = EXPERIMENT / 'results'
    run = read_json(results / 'comparison.json')
    detectors = run['results']
    assert set(detectors) == set(DETECTORS)
    main = detectors['desklib']
    keys = list(main['cells'])
    cells = [main['cells'][k] for k in keys]
    design = read_json(D_ONLY / 'design.json')
    retrieval = read_json(EXPERIMENT / 'data/lfrqa_retrieval.json')
    tech = {r['qid']: r for r in read_jsonl(D_ONLY / 'technology.jsonl')}
    gold_hit_count = sum(bool({p['pid'] for p in retrieval['passages'][i]} & set(tech[i]['gold_doc_ids']))
                         for i in design['domain_ids']['LFRQA'])
    usage = run['usage']
    attempts = sum(u['physical_attempts'] for u in usage.values())
    assert sum(u['workflows'] for u in usage.values()) == 360
    qwen, deepseek = (usage[model] for model in design['models'])
    qwen_cost = (2 * qwen['input'] + 12 * qwen['output']) / 1e6
    deepseek_upper = (3 * deepseek['input'] + 9 * deepseek['output']) / 1e6
    supported = [change for change, cell in zip(CHANGES[1:], cells[1:])
                 if cell['supports_R_over_S_and_M']]
    conclusion = ('三个迁移格中，' + '、'.join(supported) + '满足 R 更强的四项判据。'
                  if supported else '三个迁移格均未达到 R 同时强于 S 和 M 的预定判据。')
    findings = []
    for label, change, cell in zip(LABELS, CHANGES, cells):
        confirmed = [effect for effect, value in zip(EFFECT_LABELS, cell['advantage']) if value['ci95'][0] > 0]
        evidence = ('以下比较的 95% 区间下限高于零：' + '、'.join(confirmed) + '。'
                    if confirmed else '四项配对差值的区间均包含零。')
        findings.append(f'- **{change}（{label}）**。{evidence}')
    stop_count = sum(qc.get('finish_stop', 0) for qc in run['generation_quality'].values())
    invalid = [(key, sum(v for k, v in qc.items() if k.startswith('validation_') and k != 'validation_valid'))
               for key, qc in run['generation_quality'].items()]
    invalid = [f'{key} 有 {n} 份中间输出未通过结构校验' for key, n in invalid if n]
    generation_qc = f'{stop_count}/360 份终稿的结束原因为 stop。'
    if invalid:
        generation_qc += '、'.join(invalid) + '。按冻结流程处理原始输出，相关终稿计入主分析。'
    sections = ['# V3 单模块迁移实验', conclusion,
                f'每格 20 题 × seed 1729、2718，每个条件 40 份终稿。四格复用 280 份，新增 360 份，'
                f'共 {attempts} 次生成请求。S 为显式 Plan→Write，R 为 BM25 top‑3 后写作，M 为在同题、'
                '同模型、同 seed 的 D 全文上做一次审阅和修订。'
                ' [冻结设计](../../d_only_domain_generator/MODULE_TRANSFER_DESIGN_ZH.md)',
                '## Desklib 主结果',
                '以下差值单位为百分点，正值代表 R 的 AUROC 降幅更大或 FNR 增幅更大。'
                'R 相对 D 的 AUROC 降幅和 FNR 增幅都须为正，且 R 相对 S、M 的四项 95% 区间下限都须高于零，'
                '才判该格支持 R 同时强于 S 和 M。',
                table(['组合', '更换项'] + EFFECT_LABELS + ['四项判据'],
                      [[label, change] + [formatted(v) for v in cell['advantage']] +
                       ['满足' if cell['supports_R_over_S_and_M'] else '未达到']
                       for label, change, cell in zip(LABELS, CHANGES, cells)]),
                '\n'.join(findings),
                '## 各条件的 AUROC 与 FNR',
                '每格依次列 AUROC、FNR 漏检数／40。最后两列是 R 相对 D 的变化，单位为百分点。',
                table(['组合', 'D', 'S', 'R', 'M', 'R 的 AUROC 降幅', 'R 的 FNR 增幅'],
                      [[label] +
                       [f"{v['auroc']:.5f}，{v['misses']}/{v['n']}" for v in cell['conditions'].values()] +
                       [pp(cell['versus_D']['R'][k]) for k in ('auroc_reduction', 'fnr_increase')]
                       for label, cell in zip(LABELS, cells)]),
                '## R 的优势相对参照格改变了多少',
                '同一轮 bootstrap 中直接计算各迁移格减去 ASQA × Qwen 的优势。'
                '负值表示该项 R 优势比参照格小，单位为百分点。',
                table(['更换项'] + EFFECT_LABELS,
                      [[change] + [formatted(x) for x in main['change_vs_anchor'][key]]
                       for change, key in zip(CHANGES[1:], keys[1:])]),
                '## 评分与复用核验',
                '主视图使用每份答案前至多 128 个 GPT-2 token。每域用原 100 份测试人答算 AUROC，'
                '使用独立 100 份校准人答的第 96 小冻结分数作阈值，严格超过才报警。'
                '按题配对重抽 10,000 次，同题保留两个模型、两个 seed 和对应人答，另 80 份测试人答单独重抽。'
                '95% 区间为逐项百分位区间。',
                table(['数据域', 'Desklib 冻结阈值', '实际测试 FPR'],
                      [[domain, f"{point['threshold']:.6f}", f"{point['test_fp']}/100"]
                       for domain, point in main['domain_operating_points'].items()]),
                f"ASQA 沿用归档证据。LFRQA 检索库为 LoTTE technology/test 的 {retrieval['documents']:,} 份文档，"
                f"按 100 个空白词切为 {retrieval['indexed_passages']:,} 个可索引分段。"
                '用原检索分词规则和 k1=1.5、b=0.75 检索，得分并列按文档 ID、段号排序。'
                f'两个模型和两个 seed 共享逐题证据，事后核查有 {gold_hit_count}/20 题的 top‑3 命中至少一个标注来源。'
                '换域时一起变化的是问题、人答和检索库。'
                ' [逐题证据与校验和](../data/lfrqa_retrieval.json) · '
                '[LoTTE 官方语料说明](https://github.com/stanford-futuredata/ColBERT/blob/main/LoTTE.md)',
                '## 用量与生成检查',
                table(['冻结模型快照', '新终稿', '请求', '输入 token', '输出 token'],
                      [[model] + [str(usage[model][k]) for k in ('workflows', 'physical_attempts', 'input', 'output')]
                       for model in design['models']]),
                f'按设计书中的单价折算，生成费用约 {qwen_cost + deepseek_upper / 2:.2f}–'
                f'{qwen_cost + deepseek_upper:.2f} 元，区间按 DeepSeek 闲时至忙时全价计算。'
                ' [各条件生成状态和结构校验](../results/comparison.json)',
                generation_qc,
                'MAGE、SuperAnnotate 及其余检测器沿用原冻结方向。'
                ' [六检测器配对差 TSV](../results/paired_differences.tsv) · '
                '[完整指标与区间](../results/comparison.json)']
    with (results / 'paired_differences.tsv').open('w', encoding='utf8', newline='') as file:
        writer = csv.writer(file, delimiter='\t')
        writer.writerow(['detector', 'cell', 'contrast', 'estimate', 'ci95_low', 'ci95_high'])
        for name in DETECTORS:
            for key, cell in detectors[name]['cells'].items():
                for contrast, effect in zip(run['effect_order'], cell['advantage']):
                    writer.writerow([DETECTORS[name], key, contrast, effect['estimate'], *effect['ci95']])
    deliverables = EXPERIMENT / 'deliverables'
    deliverables.mkdir(exist_ok=True)
    (deliverables / 'REPORT_ZH.md').write_text('\n\n'.join(sections) + '\n', encoding='utf8')
    print(conclusion)


if __name__ == '__main__':
    main()
