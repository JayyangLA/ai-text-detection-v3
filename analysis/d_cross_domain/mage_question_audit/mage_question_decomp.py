"""Decompose the archived MAGE length experiment. No model inference is used."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

base = Path(sys.argv[1])
out = Path(sys.argv[2])
def read(name):
    return json.loads((base/name).read_text('utf8'))
design = read('design.json')
length = read('mage_length_check.json')
def key(r):
    return (r['domain'], r['task_id'], r['model'], r['seed'])
full = {key(r): r for r in read('scores.json')['rows']}
refs = {key(r): r for r in length['rows']}
assert len(refs) == 200
tokenizer = Tokenizer.from_file(str(base.parents[2]/'route_a/models/gpt2/tokenizer.json'))
def compare(a, h):
    return (a > h) + 0.5 * (a == h)
samples, question_rows, cells = [], [], {}
for dom, ids in design['domain_ids'].items():
    H = [refs[dom, i, 'human', None] for i in ids]
    hp, hm = [np.array([r[k] for r in H]) for k in ('primary','matched')]
    for model in ['human']+design['models']:
        seeds = [None] if model == 'human' else design['seeds']
        groups = []
        for i in ids:
            records = []
            for seed in seeds:
                k = (dom,i,model,seed)
                r,src=refs[k],full[k]
                assert r['primary'] == src['scores']['mage']
                tokens=tokenizer.encode(src['text'],add_special_tokens=False).ids
                primary=tokenizer.decode(tokens[:128],skip_special_tokens=False)
                matched=tokenizer.decode(tokens[:r['n']],skip_special_tokens=False)
                assert primary==src['view']
                # Record the removed tokens separately to preserve token boundary and leading whitespace.
                suffix=tokenizer.decode(tokens[r['n']:128],skip_special_tokens=False)
                row=dict(domain=dom,model=model,task_id=i,question=design['questions'][i],seed=seed,
                    primary_tokens=min(128,len(tokens)),matched_tokens=r['n'],primary_score=r['primary'],
                    matched_score=r['matched'],score_change=r['matched']-r['primary'],retained=matched,removed_from_primary=suffix)
                if model!='human':
                    p,m=r['primary'],r['matched']
                    pp,mp,pm,mm=np.array([compare(a,h) for a,h in ((p,hp),(m,hp),(p,hm),(m,hm))])
                    row.update(primary_human_wins=pp.sum(),matched_human_wins=mm.sum(),
                        ai_side_wins=((mp-pp)+(mm-pm)).sum()/2,human_side_wins=((pm-pp)+(mm-mp)).sum()/2)
                    records.append([pp,mp,pm,mm])
                samples.append(row)
            if model!='human':
                block=np.mean(records,axis=0)
                groups.append(block)
                last=samples[-len(seeds):]
                question_rows.append(dict(domain=dom,model=model,task_id=i,question=design['questions'][i],
                    mean_score_change=np.mean([r['score_change'] for r in last]),mean_abs_score_change=np.mean([abs(r['score_change']) for r in last]),
                    primary_rank=block[0].mean(),matched_rank=block[3].mean(),rank_change=(block[3]-block[0]).mean(),
                    cell_auc_contribution=(block[3]-block[0]).mean()/20))
        if not groups:continue
        pp,mp,pm,mm=np.asarray(groups).transpose(1,0,2)
        assert np.allclose([pp.mean(),mm.mean()],[length['auroc'][dom][model][v] for v in ('primary','matched')])
        cells[dom,model] = (pp,mm)
        subset=[r for r in samples if r['domain']==dom and r['model']==model]
        print(dom,model, 'components AI/H',((mp-pp+mm-pm)/2).mean(),((pm-pp+mm-mp)/2).mean(),
              'score avg/abs',np.mean([r['score_change'] for r in subset]),np.mean([abs(r['score_change']) for r in subset]),
              'pairs',round((mm-pp).sum()*2,2))
        qs=[r for r in question_rows if r['domain']==dom and r['model']==model]
        for metric in ('mean_abs_score_change','rank_change'):
            print(metric,[(r['question'],r['task_id'],round(r[metric],4)) for r in sorted(qs,key=lambda r:abs(r[metric]),reverse=True)[:4]])
        print('strongest sample',[(r['task_id'],r['seed'],round(r['score_change'],4)) for r in sorted(subset,key=lambda r:abs(r['score_change']),reverse=True)[:3]])
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open('w',encoding='utf-8-sig',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=fields,dialect='excel-tab');w.writeheader();w.writerows(rows)
write('mage_questions.tsv',question_rows)
write('mage_samples.tsv',samples)
def magnitude_gap(values):
    a,b,c,d=values
    return abs((b+d-a-c)/2)-abs((c+d-a-b)/2)
rng=np.random.default_rng(20261120)
resampled=[[],[]]
for domain in design['domain_ids']:
    ix=rng.integers(20,size=(5000,20))
    for model in design['models']:
        for v,mat in enumerate(cells[domain,model]):
            resampled[v].append(mat[ix[:,:,None],ix[:,None,:]].mean((1,2)))
delta=magnitude_gap(resampled[1])-magnitude_gap(resampled[0])
print('paired change K CI',np.quantile(delta,[.025,.975]))
for dom in design['domain_ids']:
    rows=[r for r in samples if r['model']=='human' and r['domain']==dom]
    print('humans',dom,'cut',sum(r['primary_tokens']>r['matched_tokens'] for r in rows),'largest score changes',[(r['task_id'],round(r['score_change'],5)) for r in sorted(rows,key=lambda r:abs(r['score_change']),reverse=True)[:3]])

