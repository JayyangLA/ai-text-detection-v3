"""Four-cell metrics and an item-paired bootstrap for MAGE domain/model contrasts."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'source'))
from project import read_json,atomic_json
from analysis import auc,cutoff

D=read_json(HERE/'design.json')
DOM=['ASQA','LFRQA']
MODELS=D['models']
SEEDS=D['seeds']
names={'fast_gpt2':'Fast-GPT2','desklib':'Desklib','roberta':'RoBERTa','superannotate':'SuperAnnotate','radar':'RADAR','mage':'MAGE'}
scores=read_json(HERE/'scores.json')['rows']
official=read_json(ROOT/'runs/test20_two_seeds/metrics.json')
base={z['detector']:z for z in official['comparisons'] if (z['view'],z['direction_rule'],z['operating_point'])==('primary','b21_frozen_compatible','human_calibrated')}
mage0=read_json(ROOT/'analysis/mage_test20/comparison.json')['primary']['mage']
result={}; arrays={};usage=defaultdict(Counter);lengths={}
for f in (HERE/'responses').glob('*.json'):
    x=read_json(f); r=x['response']; u=r['usage']
    usage[x['model']].update(dict(calls=1,input=u['prompt_tokens'],output=u['completion_tokens'],cached=u.get('prompt_tokens_details',{}).get('cached_tokens',0)))
    assert r['choices'][0]['finish_reason']=='stop'
for domain in DOM:
    rows=[x for x in scores if x['domain']==domain]
    cal=[x for x in rows if x['split']=='calibration']
    human=[x for x in rows if x['split']=='test' and x['model']=='human']
    assert len(cal)==len(human)==100 and {x['task_id'] for x in cal}.isdisjoint(x['task_id'] for x in human)
    testids=D['domain_ids'][domain]
    by_id={x['task_id']:x for x in human}
    human=[by_id[i] for i in testids]+[x for x in human if x['task_id'] not in testids]
    ai=[[next(x for x in rows if x['model']==model and x['task_id']==i and x['seed']==seed) for i in testids for seed in SEEDS] for model in MODELS]
    lengths[domain]={k:float(np.median([len(x['text'].split()) for x in a])) for k,a in zip(['human']+MODELS,[human]+ai)}
    result[domain]={}
    for k in names:
        sign=base[k]['sign'] if k!='mage' else 1
        def vals(rows):return [sign*x['scores'][k] for x in rows]
        C,H=vals(cal),vals(human); t=cutoff(C,.05)
        if domain=='ASQA':
            fixed=base[k]['threshold'] if k!='mage' else mage0['threshold']
            assert math.isclose(t,fixed,abs_tol=1e-6,rel_tol=1e-6);t=fixed
        cells={}
        for model,block in zip(MODELS,ai):
            A=vals(block); n=sum(v>t for v in A)
            cells[model]=dict(auroc=auc(H,A),hits=n,tpr=n/40)
        fp=sum(v>t for v in H)
        if domain=='ASQA':
            expected=base[k]['mean_over_seeds']['D'] if k!='mage' else mage0['by_condition']['D']
            assert all(math.isclose(cells[MODELS[0]][key],expected[key]) for key in ['auroc','tpr'])
        result[domain][k]=dict(cells=cells,threshold=t,cal_fp=sum(v>t for v in C),test_fp=fp,n_human=100)
        if k=='mage':
            arrays[domain]=(np.array(H),np.array([vals(a) for a in ai]).reshape(2,20,2))

def contrasts(c):
    a,b,c,d=c
    dom=((c-a)+(d-b))/2; gen=((b-a)+(d-c))/2
    return {'domain_at_qwen':c-a,'domain_at_deepseek':d-b,'generator_at_asqa':b-a,'generator_at_lfrqa':d-c,
            'domain_average':dom,'generator_average':gen,'interaction':(d-c)-(b-a),
            'abs_marginal_domain_minus_gen':abs(dom)-abs(gen),
            'avg_absolute_simple_domain_minus_gen':(abs(c-a)+abs(d-b)-abs(b-a)-abs(d-c))/2}

def bootstrap():
    rng=np.random.default_rng(20261119)
    draws=defaultdict(list)
    for _ in range(5000):
        v=[]
        for domain in DOM:
            h,a=arrays[domain]
            ix=rng.integers(0,20,20)
            # Keep a sampled question's two seeds, both models and matching human together.
            hs=np.sort(np.concatenate([h[ix],h[rng.integers(20,100,80)]]))
            for g in range(2):
                machine=a[g,ix,:].ravel()
                ranks=(np.searchsorted(hs,machine,'left')+np.searchsorted(hs,machine,'right'))/2
                v.append(float(ranks.mean()/len(hs)))
        for k,x in contrasts(v).items():draws[k].append(x)
    point=contrasts([result[d]['mage']['cells'][g]['auroc'] for d in DOM for g in MODELS])
    return {k:dict(estimate=v,ci95=np.quantile(draws[k],[.025,.975]).tolist()) for k,v in point.items()}

effects=bootstrap()
atomic_json(HERE/'results.json',dict(by_domain=result,mage_contrasts=effects,bootstrap_replicates=5000,human_and_answer_median_words=lengths,new_usage=usage))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,row))+' |' for row in rows])
sections=['# B3 仅 D 组：ASQA 与 LFRQA 技术域 × Qwen 与 DeepSeek',
'每格 20 题、每题两个 seed，共 40 份直接写作答案。ASQA/Qwen 的 40 份答案和检测分数复用 B3。其余三格新增 120 份。所有新生成都沿用原始 Writer 模板、空检索和空提纲、temperature=0.7、非思考、输出上限 256、请求 seed 1729/2718。第二模型采用同一百炼端点的 deepseek-v4-flash-0731。原先拟用的 DeepSeek-V3.2 首次请求返回 404，没有生成答案；在任何新答案成功前更换为可用快照。',
'ASQA 使用既有人工参照、20 题及档案，原始 Qwen 生成批次较早。LFRQA 采用作者 technology 域无引用编号的 answer 字段，以 40–120 个空白词和去重筛选，通过固定哈希抽 100 份校准人答及 100 份测试人答，再从测试池按哈希选 20 题；生成题排除一道涉及具体钓鱼事件手法复盘的问题。两模型共用域内题目，不向生成器提供人答。[题单与规则](design.json) · [数据来源](https://github.com/awslabs/rag-qa-arena/tree/9dd32dc344237a78108771b8e862ee9151647f61)',
'## 六检测器四格比较','每格给出 AUROC / AI 检出数（分母 40）。末两列为测试人答误报（分母各 100）。输入为原文前至多 128 个 GPT-2 token。沿用 B3 冻结方向（Fast-GPT2、旧 RoBERTa 反向）；每个域只用自己的 100 份人答校准，第 96 小分数为阈值，严格超过才报警，同域两模型用同一阈值。',
table(['检测器','ASQA/Qwen','ASQA/DeepSeek','技术域/Qwen','技术域/DeepSeek','ASQA 误报','技术域误报'],[
    [names[k]]+[f"{result[d][k]['cells'][g]['auroc']:.4f} / {result[d][k]['cells'][g]['hits']}" for d in DOM for g in MODELS]+[result[d][k]['test_fp'] for d in DOM] for k in names]),
'## MAGE 的域差和生成器差','域差取 LFRQA−ASQA；生成器差取 DeepSeek−Qwen。以下为 AUROC 差及按题 bootstrap 的探索性 95% 区间。分别在两域内重抽独立题；两模型和两个 seed 保持配对，20 份配对人答随题抽，剩下 80 份人答单独重抽。每域固定 20 题，不能泛化为所有领域或所有生成器。',
table(['对比','AUROC 差','95% 区间'],[[k,f"{z['estimate']:+.4f}",f"[{z['ci95'][0]:+.4f}, {z['ci95'][1]:+.4f}]"] for k,z in effects.items()]),
'平均有向差衡量整体方向；绝对平均差的差值大于零代表域差较大。另列先取各简单差的绝对值再平均的比较，以免反向效应抵消。交互为“技术域生成器差减 ASQA 生成器差”。',
'## 文本长度与用量',table(['域','测试人答中位词数','Qwen','DeepSeek'],[[d]+[lengths[d][k] for k in ['human']+MODELS] for d in DOM]),
table(['新增模型','调用','输入 token','输出 token','报告缓存输入'],[[g]+[usage[g][k] for k in ['calls','input','output','cached']] for g in MODELS]),
'[逐条文本与六套原始分数](scores.json) · [各域阈值、检出率和完整区间](results.json) · [生成](generate.py) · [检测](score.py) · [统计](compare.py)']
(HERE/'REPORT_ZH.md').write_text('\n\n'.join(sections)+'\n','utf8')
print(sections[5]);print(effects);print(usage, lengths)
