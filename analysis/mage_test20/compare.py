"""Compare MAGE with V3's five published operating rules on identical archived views."""
from collections import Counter
import math
from score_mage import OUT, RUN, read_json, atomic_json
from analysis import auc, cutoff

O = ['D','R','M','RM','P','RP','PM','RPM']
NAMES = {'fast_gpt2':'Fast-GPT2', 'desklib':'Desklib', 'roberta':'RoBERTa',
         'superannotate':'SuperAnnotate', 'radar':'RADAR', 'mage':'MAGE'}


def main():
    b, metrics, mage = [read_json(p) for p in (RUN/'scores.json', RUN/'metrics.json', OUT/'scores.json')]
    assert b['payload_sha256'] == mage['input_payload_sha256']
    index = {r['sample_id']: r for r in b['rows']}
    official = {(z['detector'],z['view']):z for z in metrics['comparisons']
                if z['direction_rule']=='b21_frozen_compatible' and z['operating_point']=='human_calibrated'}
    samples = mage['rows']
    chosen = {r['task_id'] for r in samples if r['label']==1}
    assert len(chosen)==20
    results = {}
    for view in ('primary','matched'):
        eligible = [r for r in samples if view in r['views']]
        cal = [r for r in eligible if r['split']=='calibration']
        human = [r for r in eligible if r['split']=='test' and r['label']==0]
        ai = [r for r in eligible if r['label']==1]
        assert len(cal)==100 and len(human)==(100 if view=='primary' else 20)
        assert all(r['views']['matched']==r['views']['primary'] for r in cal)
        assert len(ai)==320 and all(index[r['sample_id']]['views'][view]['text_sha256']==r['views'][view] for r in eligible)
        if view=='matched':
            assert {r['task_id'] for r in human}==chosen
            for i in chosen:
                group=[r for r in ai+human if r['task_id']==i]
                assert len(group)==17 and len({index[r['sample_id']]['views'][view]['gpt2_tokens'] for r in group})==1
        results[view]={}
        for k in NAMES:
            old=official.get((k,view))
            def score(r):
                if k=='mage':
                    pred=mage['predictions'][r['views'][view]]
                    a,h=pred['logits']
                    assert abs(1/(1+math.exp(h-a))-pred['machine_probability'])<2e-7
                    return pred['machine_probability']
                return old['sign']*index[r['sample_id']]['views'][view]['scores'][k]
            C=list(map(score,cal)); H=list(map(score,human)); A=list(map(score,ai))
            threshold=cutoff(C,.05)
            if old:
                assert math.isclose(old['threshold'],threshold,rel_tol=1e-6,abs_tol=1e-6)
                threshold=old['threshold']
            alerts=lambda scores:sum(x>threshold for x in scores)
            by={}
            for cond in O:
                block=[r for r in ai if r['condition']==cond]
                assert Counter(r['seed'] for r in block)=={1729:20,2718:20}
                S=list(map(score,block))
                avg=sum(auc(H,[score(r) for r in block if r['seed']==seed]) for seed in (1729,2718))/2
                assert math.isclose(avg,auc(H,S))
                by[cond]=dict(hits=alerts(S),n=len(S),tpr=alerts(S)/len(S),auroc=avg)
                if old:
                    orig=old['mean_over_seeds'][cond]
                    assert all(math.isclose(by[cond][m],orig[m]) for m in ['tpr','auroc'])
                    assert math.isclose(alerts(H)/len(H),orig['fpr'])
            same=[score(r) for r in human if r['task_id'] in chosen]
            assert len(same)==20
            results[view][k]=dict(threshold=threshold,calibration_n=len(C),calibration_alerts=alerts(C),
                hits=alerts(A),n=len(A),test_fp=alerts(H),human_n=len(H),auroc=auc(H,A),
                same20_fp=alerts(same),same20_auroc=auc(same,A),by_condition=by)
    atomic_json(OUT/'comparison.json',results)
    def table(header,rows):
        return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+
                         ['| '+' | '.join(map(str,r))+' |' for r in rows])
    def pct(a,n):
        return f'{100*a/n:.2f}%'
    doc=['# V3 正式答案：MAGE 与原五个检测器',
         '固定 20 题、两个 seed、八组共 320 个条件输出。MAGE 对已归档的观测正文做新增本地推理；原五个检测器逐行复用正式分数，八组 TPR、AUROC 及测试人答误报率均与原 metrics.json 核对。',
         'MAGE 使用作者发布的 yaful/MAGE Longformer（权重版本 0d82ca0fdf6ebef5babb813cc11bd8eb2552c846），取 softmax 第 0 类作为 AI 分数。原五个检测器沿用 v3 正式测试的冻结方向，其中 Fast-GPT2 和 RoBERTa 按反向评分。每个检测器独立使用 100 份校准人答；取升序第 96 个分数，严格大于阈值报警。测试人答独立计算误报。该操作点的目标 FPR 为 5%。[作者权重](https://huggingface.co/yaful/MAGE) · [标签定义](https://github.com/yafuly/MAGE)',
         '每格为「AI 检出率 / AUROC」，每组 40 份 AI 答案。D 直接写作，S 先规划，R 用检索，M 做一轮审阅修订。AUROC 以两 seed 分别计算后等权平均。']
    display_names = {'P': 'S', 'RP': 'SR', 'PM': 'SM', 'RPM': 'SRM'}
    condition_headers = [display_names.get(condition, condition) for condition in O]
    for view,title in [('primary','主视图：每篇前至多 128 个 GPT-2 token'),('matched','同题等长：每题 16 份 AI 答案与 1 份人答取共同前缀')]:
        doc+=['## '+title, table(['检测器']+condition_headers+['测试人答误报','合并检出/320','合并 AUROC'],[
            [NAMES[k]]+[f"{pct(z['by_condition'][c]['hits'],40)} / {z['by_condition'][c]['auroc']:.3f}" for c in O]+
            [f"{z['test_fp']}/{z['human_n']}",z['hits'],f"{z['auroc']:.3f}"] for k,z in results[view].items()])]
    doc+=['## 固定同一批 20 份测试人答后的比较',
          table(['检测器','主视图 AUROC','等长 AUROC','主视图误报/20','等长误报/20'],[
              [NAMES[k],f"{results['primary'][k]['same20_auroc']:.3f}",f"{results['matched'][k]['same20_auroc']:.3f}",
               results['primary'][k]['same20_fp'],results['matched'][k]['same20_fp']] for k in NAMES]),
          '同题等长沿用 V3 的校准方式：校准人答仍使用各自的主前缀。等长前缀会同时改变可见长度和后半段信息；等长测试集的实际误报率可偏离 5%。',
          '[逐样本 MAGE 分数、两类 logits 与输入哈希](scores.json) · [六检测器数值表及阈值](comparison.json) · [推理脚本](score_mage.py) · [统计脚本](compare.py)']
    (OUT/'REPORT_ZH.md').write_text('\n\n'.join(doc)+'\n','utf8')
    for v in results: print(v,results[v]['mage'],flush=True)


if __name__=='__main__':
    main()
