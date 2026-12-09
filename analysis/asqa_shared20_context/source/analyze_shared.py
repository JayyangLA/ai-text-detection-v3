"""Paired module contrasts in the two generators on the original ASQA questions."""
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parents[1]
V3 = OUT.parents[1]
CTX = V3 / 'formal/module_context_asqa_deepseek'
sys.path.insert(0, str(CTX / 'source'))
from analyze_context import CONDITIONS, METRICS, read_json, intervals, resampling, key, table
from analyze import archived_scores

def contrasts(value, control, target):
    # Last dimension is AUROC and FNR. Lower AUROC and higher FNR favour R.
    return (value[..., target, :] - value[..., control, :]) * [-1, 1]

def measure(values, human, threshold, weights, specs):
    qw, hw = weights
    ranks = values[..., None] - human
    ranks = ((ranks > 0) + .5 * (ranks == 0)).mean(axis=2)
    misses = (values <= threshold).mean(axis=2)
    point = np.stack([ranks.mean(axis=(1, 2)), misses.mean(axis=1)], axis=-1)
    auc_draw = np.stack([((qw @ rank) * hw).sum(axis=1) for rank in ranks], axis=1)
    draw = np.stack([auc_draw, qw @ misses.T], axis=-1)
    def effects(v):
        rows = []
        for spec in specs.values():
            pairs = []
            for state in ['off','on']:
                target, control = map(CONDITIONS.index, spec[state])
                pairs.append(contrasts(v, control, target))
            rows.extend([*pairs, pairs[1] - pairs[0]])
        return np.stack(rows, axis=-2)
    return point, effects(point), effects(draw)

design = read_json(CTX / 'data/design.json')
exp = V3 / 'formal/module_transfer_40'
base = read_json(exp / 'data/design.json')
ids = base['original_ids']['ASQA']
seeds = design['seeds']
models = base['models']
specs = design['contrasts']
v3 = read_json(V3 / 'runs/test20_two_seeds/scores.json')
mage = read_json(V3 / 'analysis/mage_test20/scores.json')
v3_metrics = read_json(V3 / 'analysis/mage_test20/comparison.json')['primary']
baseline = read_json(V3 / 'analysis/d_cross_domain/scores.json')['rows']
archive = read_json(exp / 'results/comparison.json')['results']
assert mage['input_payload_sha256'] == v3['payload_sha256']
assert len(set(ids)) == 20 and set(ids) <= set(design['ids']) and seeds == [1729,2718]
assert set(ids) == {r['task_id'] for r in v3['rows'] if r['label'] == 1}
weights = resampling(100, 20, design['bootstrap_replicates'], np.random.default_rng(design['bootstrap_seed']))
mapping = {'P':'S', 'PM':'SM', 'RP':'SR'}
labels = {'desklib':'Desklib','mage':'MAGE','superannotate':'SuperAnnotate','roberta':'RoBERTa','fast_gpt2':'Fast-GPT2','radar':'RADAR'}
summary = {}
for det, label in labels.items():
    old = archive[det]
    sign = old['sign']
    ai, humans = archived_scores(det,v3,mage,baseline,sign,models[0])
    operating = old['domain_operating_points']['ASQA']
    threshold = operating['threshold']
    test = humans['ASQA','test']
    h = np.array([test[i] for i in ids] + [x for i,x in test.items() if i not in ids])
    assert len(h) == 100 and sum(h > threshold) == v3_metrics[det]['test_fp']
    for row in v3['rows']:
        if row['split'] != 'test':
            continue
        view = row['views']['primary']
        score = sign * (mage['predictions'][view['text_sha256']]['machine_probability'] if det == 'mage' else view['scores'][det])
        if not row['label']:
            assert np.isclose(test[row['task_id']], score, atol=1e-7)
            continue
        c = mapping.get(row['condition'],row['condition'])
        k = ('ASQA', models[0], row['task_id'], row['seed'], c)
        if c in ('RM','SM','SR'):
            assert k not in ai
            ai[k] = score
    for row in read_json(CTX / f'results/scores/{det}.json')['rows']:
        k = key(row)
        assert k not in ai
        ai[k] = sign * row['score']
    estimates = []
    for model in models:
        v = np.array([[[ai['ASQA',model,i,s,c] for s in seeds] for i in ids] for c in CONDITIONS])
        assert np.isfinite(v).all()
        point, effect, draw = measure(v,h,threshold,weights,specs)
        for c in CONDITIONS[:4]:
            prev = old['original20']['ASQA/'+model]['conditions'][c]
            np.testing.assert_allclose(point[CONDITIONS.index(c)], [prev['auroc'],prev['fnr']])
        if model == models[0]:
            for c, p in zip(CONDITIONS, point):
                original = {v:k for k,v in mapping.items()}.get(c,c)
                prev = v3_metrics[det]['by_condition'][original]
                np.testing.assert_allclose(p,[prev['auroc'],1-prev['tpr']],atol=1e-12)
        estimates.append((effect,draw))
    estimates.append(tuple(q-d for q,d in zip(*estimates)))
    summary[label] = {}
    for model,(effect,draw) in zip(['Qwen','DeepSeek','Qwen−DeepSeek'],estimates):
        summary[label][model] = [intervals(p,b) for p,b in zip(effect,draw.transpose(1,0,2))]

import json
(OUT/'results/paired.json').write_text(json.dumps(dict(ids=ids,seeds=seeds,models=models,comparisons=specs,
    states=['off','on','change'],metrics=METRICS,bootstrap_seed=design['bootstrap_seed'],
    replicates=design['bootstrap_replicates'],results=summary),ensure_ascii=False,indent=2),encoding='utf8')
def fmt(x):
    return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(round(100*v,9) for v in [x['estimate'],*x['ci95']]))
parts = ['# ASQA 共有 20 题的条件模块对照',
         '每个模型每条件 20 题 × 2 seed。使用前至多 128 个 GPT-2 token、同一组 100 份测试人答、ASQA 冻结阈值和方向。差值单位为百分点，正数表示 R 带来的 AUROC 降幅或漏检率增幅更大。',
         '两模型、各条件、两 seed 及同题人答共同按题重抽，其余 80 份人答另外重抽，共 10,000 次。方括号为逐项 95% 百分位区间，未作多重比较校正。优势变化与跨模型差均在同一轮重抽内相减。']
for j,(title,off,on) in enumerate([('开 M 前后 R 对 S','R 对 S','RM 对 SM'),('开 S 前后 R 对 M','R 对 M','SR 对 SM')]):
    parts.append('## '+title)
    for m,metric in enumerate(['AUROC 降幅','漏检率增幅']):
        rows = []
        for label, data in summary.items():
            for model,z in data.items():
                rows.append([label,model,*[fmt(z[3*j+k][m]) for k in range(3)]])
        parts += ['### '+metric,table(['检测器','生成器或生成器差值',off,on,'优势变化'],rows)]
(OUT/'deliverables/REPORT_ZH.md').write_text('\n\n'.join(parts)+'\n',encoding='utf8')
