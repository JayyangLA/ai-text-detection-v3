import csv, json, sys
from itertools import product
from pathlib import Path
import numpy as np

base,out = map(Path,sys.argv[1:])
def read(path): return json.loads((base/path).read_text(encoding='utf-8'))
b=read('runs/test20_two_seeds/scores.json')['rows']
m=read('analysis/mage_test20/scores.json')
ref=read('analysis/mage_test20/comparison.json')['primary']
mi={r['sample_id']:r for r in m['rows']}
ai=[r for r in b if r['label']==1 and r['split']=='test']
hum=[r for r in b if r['label']==0 and r['split']=='test']
ids=sorted({r['task_id'] for r in ai})
assert len(ids)==20 and len(ai)==320 and len(hum)==100
order=['D','P','R','M','RP','PM','RM','RPM']
rng=np.random.default_rng(20261120)
indices=rng.integers(0,len(ids),size=(10000,len(ids)))
rows=[]
for name,report in ref.items():
    def score(r):
        if name=='mage': return m['predictions'][mi[r['sample_id']]['views']['primary']]['machine_probability']
        raw=r['views']['primary']['scores'][name]
        return -raw if name in ('fast_gpt2','roberta') else raw
    h=np.array([score(r) for r in hum])
    for metric in ('AUROC_drop','FNR_rise'):
        def val(r):
            s=score(r)
            if metric=='FNR_rise':return float(s<=report['threshold'])
            return 1-np.mean((s>h)+0.5*(s==h))
        condition={}
        for c in order:
            condition[c]=np.array([np.mean([val(r) for r in ai if r['task_id']==i and r['condition']==c]) for i in ids])
            old=report['by_condition'][c]
            assert np.isclose(condition[c].mean(),1-old['auroc' if metric=='AUROC_drop' else 'tpr'])
        effects={v: np.mean([x for c,x in condition.items() if v in c],axis=0)-np.mean([x for c,x in condition.items() if v not in c],axis=0) for v in 'PRM'}
        for a,z in [('P',None),('R',None),('M',None),('R','P'),('R','M'),('P','M')]:
            x=effects[a] if z is None else effects[a]-effects[z]
            lo,hi=np.percentile(x[indices].mean(axis=1)*100,[2.5,97.5])
            rows.append(dict(detector=name,metric=metric,contrast=a if not z else a+'-'+z,estimate_pp=x.mean()*100,lower95_pp=lo,upper95_pp=hi))
        print(name,metric,' '.join(f"{r['contrast']} {r['estimate_pp']:.2f} [{r['lower95_pp']:.2f},{r['upper95_pp']:.2f}]" for r in rows[-6:]))
with (out/'b3_module_effects_primary.tsv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),dialect='excel-tab'); w.writeheader();w.writerows(rows)

