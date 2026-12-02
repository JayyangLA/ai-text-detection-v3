"""Estimate TPR and change in same-20 AUROC, resampling whole ASQA questions at fixed thresholds."""
import argparse
import json
import numpy as np
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    route=args.route
    bundle=json.loads((route/'runs/test20_two_seeds/scores.json').read_text('utf8'))
    cutoffs=json.loads((route/'provenance/primary_frozen_cutoffs.json').read_text('utf8'))['cutoffs']
    rows=bundle['rows']
    ids=sorted({r['task_id'] for r in rows if r['label']==1})
    draws=np.random.default_rng(20261119).integers(0,len(ids),(5000,len(ids)))
    weights=np.array([np.bincount(draw,minlength=len(ids))/len(ids) for draw in draws])
    result={}
    for name,spec in bundle['registry'].items():
        sign=spec['b21_frozen_sign']
        def scores(q,v,l):
            return [sign*r['views'][v]['scores'][name] for r in rows if r['task_id']==q and r['label']==l]
        auc_tables=[]
        for view in ('primary','matched'):
            positive=np.array([scores(q,view,1) for q in ids])
            negative=np.array([scores(q,view,0)[0] for q in ids])
            if view=='primary':
                question_rates=(positive>cutoffs[name]['b21_frozen_compatible']).mean(axis=1)
            pairs=positive[:,:,None]-negative[None,None,:]
            auc_tables.append(((pairs>0)+0.5*(pairs==0)).mean(axis=1))
        change=auc_tables[1]-auc_tables[0]
        values=(weights@change*weights).sum(axis=1)
        result[name]={'frozen_tpr':float(question_rates.mean()),'fixed_threshold_tpr_ci':np.quantile(weights@question_rates,[.025,.975]).tolist(),
            'matched_minus_primary_same20_auc':float(change.mean()),'paired_change_ci':np.quantile(values,[.025,.975]).tolist()}
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=1))

if __name__=='__main__':
    main()

