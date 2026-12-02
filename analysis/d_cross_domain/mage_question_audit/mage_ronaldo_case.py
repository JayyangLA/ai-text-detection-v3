"""Replay the four-fixed MAGE comparison and extract the five Ronaldo answers."""
import sys, csv, json
from pathlib import Path
from fractions import Fraction
from itertools import product
base,out = map(Path,sys.argv[1:])
audit=base/'mage_question_audit'
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def read(name):return json.loads((base/name).read_text('utf8'))
design=read('design.json')
q,s=design['models']
cr='-5915617794689671991'
key='technology-forum-test-1585'
tab='technology-forum-test-1656'
fixed={'ASQA':{'8374920161078411955','-4465070934230250382'},'LFRQA':{'technology-forum-test-1764','technology-forum-test-12'}}
domains=list(fixed)
views=['primary','matched']
ids={d:set(design['domain_ids'][d])-fixed[d] for d in domains}
scores={(r['task_id'],r['model'],r['seed']):r for r in read('mage_length_check.json')['rows']}
raw={(r['task_id'],r['model'],r['seed']):r for r in read('scores.json')['rows'] if r['split']=='test'}
def wins(ai,hs,v):
    return sum(Fraction(2*(a[v]>h[v])+(a[v]==h[v]),2) for a,h in product(ai,hs))
def humans(hids):return [scores[i,'human',None] for i in sorted(hids)]
def ais(aids,model):return [scores[i,model,seed] for i in sorted(aids) for seed in design['seeds']]
def win(aids,hids,model,v):return wins(ais(aids,model),humans(hids),v)
def auc(kept,model,v):return win(kept,kept,model,v)/(2*len(kept)**2)
cases={}
for d in domains:
    for extra in ids[d]:
        cases[d,extra]={(model,v):auc(ids[d]-{extra},model,v) for model in (q,s) for v in views}
for row in table(audit/'mage_fixed_four.tsv'):
    for v in views:
        a,b=[cases['ASQA',row['asqa_id']][model,v] for model in (q,s)]
        c,e=[cases['LFRQA',row['lfrqa_id']][model,v] for model in (q,s)]
        domain=(c+e-a-b)/2; generator=(b+e-a-c)/2
        if v=='matched': assert generator<0 and domain<0 and abs(generator)-abs(domain)==c-b
        assert abs(float(abs(generator)-abs(domain))-float(row[v+'_K'])) < 1e-14
for v in views:
    ar=ids['ASQA']
    print(v,'AS DS before/after',float(auc(ar,s,v)),float(auc(ar-{cr},s,v)))
    print('remaining AS DS others extremes', [float(fn(cases['ASQA',i][s,v] for i in ar-{cr})) for fn in (min,max)])
    print('LQ range', [float(fn(cases['LFRQA',i][q,v] for i in ids['LFRQA'])) for fn in (min,max)])
    rest=ar-{cr}
    print('own AI vs other humans,other AI vs own human,own/own; remaining wins',*[float(x) for x in (win({cr},rest,s,v),win(rest,{cr},s,v),win({cr},{cr},s,v),win(rest,rest,s,v))])
    for i in (key,tab):
        aq,ad=[cases['ASQA',cr][model,v] for model in (q,s)]
        lq,ld=[cases['LFRQA',i][model,v] for model in (q,s)]
        print('omit',i,'AQ AD LQ LD K',*[round(float(x),6) for x in (aq,ad,lq,ld,lq-ad)])
        common=ids['LFRQA']-{key,tab}
        remain=({key,tab}-{i})
        print('common; added AI vs common H; common AI vs added H; own/own',*[float(x) for x in (win(common,common,q,v),win(remain,common,q,v),win(common,remain,q,v),win(remain,remain,q,v))])
for row in table(audit/'mage_samples.tsv'):
    if row['task_id'] not in (key,tab) or row['model'] not in ('human',q):continue
    print(row['task_id'],row['model'],row['seed'],row['matched_score'],row['retained'][:155])
answers=[]
for row in table(audit/'mage_samples.tsv'):
    if row['task_id']!=cr:continue
    model=row['model'];seed=int(row['seed']) if row['seed'] else None
    score=scores[cr,model,seed]; original=raw[cr,model,seed]
    assert original['text']==row['retained']+row['removed_from_primary'] and original['view']==original['text']
    rec=dict(model=model,seed=seed,primary_tokens=row['primary_tokens'],matched_tokens=row['matched_tokens'],
             original=original['text'],retained=row['retained'],removed=row['removed_from_primary'])
    for v in views:
        hs=humans(ids['ASQA'])
        rec[v+'_score']=score[v]
        rec[v+'_humans_below_of_18']=sum(h[v]<score[v] for h in hs)
        rec[v+'_humans_equal_of_18']=sum(h[v]==score[v] for h in hs)
    print('CR',model,seed,[(rec[v+'_humans_below_of_18'],rec[v+'_humans_equal_of_18']) for v in views])
    answers.append(rec)
assert len(answers)==5
with (out/'mage_ronaldo_answers.tsv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(answers[0]),dialect='excel-tab')
    w.writeheader();w.writerows(answers)


