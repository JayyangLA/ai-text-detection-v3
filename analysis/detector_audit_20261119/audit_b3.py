"""Verify B3 labels and reconstruct the operating points, input views and length diagnostics."""
import argparse
import hashlib
import json
import math
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
from statistics import mean, median

def auc(human, ai):
    ordered = sorted(human)
    ranks = [0.5 * (bisect_left(ordered, x) + bisect_right(ordered, x)) for x in ai]
    return mean(ranks) / len(ordered)

def windows(text, n):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [tuple(words[i:i+n]) for i in range(len(words)-n+1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.route
    sys.path.insert(0, str(root/'source'))
    from project import read_json, read_jsonl, load_config, file_sha
    from analysis import validate_bundle
    config = load_config()
    run = root / 'runs/test20_two_seeds'
    bundle = read_json(run/'scores.json')
    validate_bundle(bundle, config)
    tasks = read_jsonl(root/'data/tasks.jsonl')
    refs = {r['task_id']:r['passages'] for r in read_jsonl(root/'data/retrieval.jsonl')}
    raw = read_json(root.parent/'route_b/data/raw/ASQA.json')['dev']
    manifest = read_json(root/'formal/test20/manifest.json')
    for key, path in [('tasks','data/tasks.jsonl'),('retrieval','data/retrieval.jsonl'),('protocol','source/protocol.json')]:
        assert file_sha(root/path) == manifest['sampling'][key+'_sha256']
    assert all(t['annotation_index']==0 and t['human_text']==raw[t['task_id']]['annotations'][0]['long_answer'].strip() for t in tasks)
    assert len({t['task_id'] for t in tasks}) == len(tasks)
    pairs = [(a,b) for a in ('dev','calibration','test') for b in ('dev','calibration','test') if a<b]
    for key in ('question','human_text'):
        groups = {s:{' '.join(t[key].casefold().split()) for t in tasks if t['split']==s} for s in ('dev','calibration','test')}
        assert all(not groups[a].intersection(groups[b]) for a,b in pairs)
    rows = bundle['rows']
    ai = [r for r in rows if r['label']==1]
    human = [r for r in rows if r['label']==0 and r['split']=='test']
    cal = [r for r in rows if r['label']==0 and r['split']=='calibration']
    completed = read_json(run/'outputs.json')
    assert set((r['task_id'],r['seed'],r['condition']) for r in ai) == {
        (t,s,c) for t in manifest['task_ids'] for s in manifest['seeds'] for c in bundle['conditions']}
    input_texts = {r['sample_id']:r['final_text'] for r in rows}
    assert len(completed) == len(ai) == 320 and len(cal)==len(human)==100
    assert all(r['final_text']==input_texts[r['sample_id']] and hashlib.sha256(r['final_text'].encode()).hexdigest()==r['text_sha256'] and r['finish_reason']!='length' for r in completed)
    assert all(r['final_text']==next(t['human_text'] for t in tasks if t['task_id']==r['task_id']) for r in human+cal)
    targets = set(manifest['task_ids'])
    same = [r for r in human if r['task_id'] in targets]
    measures = {}
    cutoffs = read_json(root/'provenance/primary_frozen_cutoffs.json')['cutoffs']
    def measure(h, v, sign, name, threshold):
        values = lambda rs:[sign*r['views'][v]['scores'][name] for r in rs]
        pos, neg = values(ai),values(h)
        return dict(auroc=auc(neg,pos), ai_alerts=sum(x>threshold for x in pos), human_alerts=sum(x>threshold for x in neg),
                    humans=len(h), threshold=threshold)
    for name,spec in bundle['registry'].items():
        results = {}
        for direction, sign in [('official_ai_positive',1),('b21_frozen_compatible',spec['b21_frozen_sign'])]:
            for tag, view, h in [('primary','primary',human),('full','native_full',human),('primary_same20','primary',same),('matched_same20','matched',same)]:
                calibrated=sorted(sign*r['views'][view]['scores'][name] for r in cal)[95]
                if view=='primary':
                    assert math.isclose(calibrated,cutoffs[name][direction],rel_tol=1e-6,abs_tol=1e-6)
                    calibrated=cutoffs[name][direction]
                results[tag+'_'+direction] = measure(h,view,sign,name,calibrated)
        measures[name]=results
    def lengths(group):
        words=[len(r['final_text'].split()) for r in group]
        tokens=[r['views']['native_full']['gpt2_tokens'] for r in group]
        return dict(n=len(group), word_range=[min(words),max(words)], median_words=median(words),
                    median_tokens=median(tokens), over128=sum(x>128 for x in tokens), target70_90=sum(70<=x<=90 for x in words))
    def overlap(r):
        gs=windows(r['final_text'],5)
        source=set(g for p in refs[r['task_id']] for g in windows(p['text'],5))
        return sum(g in source for g in gs)/len(gs) if gs else 0
    effects = {c:mean(overlap(r) for r in ai if r['condition']==c) for c in bundle['conditions']}
    length_auc = auc([len(r['final_text'].split()) for r in human],[len(r['final_text'].split()) for r in ai])
    radar_err = []
    roberta_err = []
    for r in rows:
        for v in r['views'].values():
            if v['status']!='success': continue
            a,b=v['audit']['radar']['logits']
            radar_err.append(abs(1/(1+math.exp(b-a))-v['scores']['radar']))
            a,b=v['audit']['roberta']['logits']
            roberta_err.append(abs(a-b-v['scores']['roberta']))
    result=dict(counts=dict(Counter(t['split'] for t in tasks)), official_dev_count=len(raw),
            source_exact_first_references=len(tasks),unique_ai_texts=len({r['final_text'] for r in ai}),
            exact_ai_human_duplicates=len({r['final_text'] for r in ai}&{t['human_text'] for t in tasks}),
            max_radar_logit_error=max(radar_err),max_roberta_logit_error=max(roberta_err),
            views_checked=len(radar_err), lengths={s:lengths(rows_) for s,rows_ in [('ai',ai),('human100',human),('human20',same),('calibration100',cal)]},
            words_length_only_auc=length_auc,common_lengths=sorted(r['views']['matched']['gpt2_tokens'] for r in same),
            per_answer_source_fivegram_fraction_mean=effects, matched_humans_source_overlap_mean=mean(overlap(r) for r in same),
            measures=measures)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='measures'},indent=1))
    for n,m in measures.items():print(n,[(k,round(v['auroc'],4),v['ai_alerts'],v['human_alerts']) for k,v in m.items() if 'b21' in k or k=='primary_official_ai_positive'])

if __name__=='__main__':
    main()

