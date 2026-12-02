from pathlib import Path
import json
import numpy as np

p=Path(__file__).resolve().parent
res=json.loads((p/'mage_length_check.json').read_text('utf8'))
design=json.loads((p/'design.json').read_text('utf8'))
rng=np.random.default_rng(20261119)
models=design['models']
summary={}
for view in ('primary','matched'):
    def differences(v):
        a,b,c,d=v
        dom=(c+d-a-b)/2
        gen=(b+d-a-c)/2
        return [dom,gen,abs(gen)-abs(dom)]
    cells=[]
    draws=[]
    for domain,ids in design['domain_ids'].items():
        rows={(x['task_id'],x['model'],x['seed']):x[view] for x in res['rows'] if x['domain']==domain}
        h=np.array([rows[i,'human',None] for i in ids])
        ix=rng.integers(0,len(ids),size=(5000,len(ids)))
        for g in models:
            ai=np.array([[rows[i,g,s] for s in design['seeds']] for i in ids])
            comp=(ai[:,:,None]>h)+0.5*(ai[:,:,None]==h)
            kernel=comp.mean(axis=1)
            estimates=kernel[ix[:,:,None],ix[:,None,:]].mean(axis=(1,2))
            draws.append(estimates)
            cells.append(kernel.mean())
    names=['domain_average','generator_average','abs_generator_minus_domain']
    summary[view]={k:dict(estimate=float(pt),ci95=np.quantile(dr,[.025,.975]).tolist()) for k,pt,dr in zip(names,differences(cells),differences(draws))}
(p/'length_contrasts.json').write_text(json.dumps(summary,indent=2),'utf8')
print(summary)
