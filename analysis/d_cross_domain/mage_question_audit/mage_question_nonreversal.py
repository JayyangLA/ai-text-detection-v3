"""Count loss of the original MAGE reversal conditional on deleting or retaining each question."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    audit=args.source/'mage_question_audit'
    sys.path.insert(0,str(audit))
    from mage_exhaustive_drop3 import DOMAINS, VIEWS, cell_numerators, margin_numerator
    design=json.loads((args.source/'design.json').read_text('utf8'))
    previous=json.loads((audit/'mage_exhaustive_drop3.json').read_text('utf8'))
    archive=json.loads((args.source/'mage_length_check.json').read_text('utf8'))
    scores={(r['domain'],r['task_id'],r['model'],r['seed']):r for r in archive['rows']}
    triples=list(combinations(range(20),3))
    deleted=np.zeros((len(triples),20),dtype=np.int64)
    for j,t in enumerate(triples):
        deleted[j,list(t)]=1
    kept=1-deleted
    margins=[]
    for view in VIEWS:
        cells=[]
        for domain in DOMAINS:
            ids=design['domain_ids'][domain]
            for model in design['models']:
                n=cell_numerators(scores,domain,ids,model,design['seeds'],view,kept)
                cells.append(n[:,None] if domain=='ASQA' else n[None,:])
        margins.append(margin_numerator(cells))
    primary,matched=margins
    fail=(primary<=0)|(matched>=0)
    num_fail=int(fail.sum())
    assert fail.size==previous['combinations'] and fail.size-num_fail==previous['strict_original_reversal']
    rows=[]
    for axis,domain in enumerate(DOMAINS):
        by_triple=fail.sum(axis=1-axis)
        counts=by_triple@deleted
        assert counts.sum()==3*num_fail
        for i,q in enumerate(design['domain_ids'][domain]):
            n_del=int(deleted[:,i].sum())*len(triples)
            n_keep=fail.size-n_del
            f_del=int(counts[i])
            f_keep=num_fail-f_del
            r_del=f_del/n_del
            r_keep=f_keep/n_keep
            rows.append(dict(domain=domain,question_id=q,question=design['questions'][q],prior_six=q in previous['targeted_ids'],
                             nonreversals_if_deleted=f_del,all_if_deleted=n_del,nonreversals_if_kept=f_keep,all_if_kept=n_keep,
                             pct_question_deleted_among_nonreversals=100*f_del/num_fail,
                             pct_nonreversal_if_deleted=100*r_del,pct_nonreversal_if_kept=100*r_keep,
                             difference_pp=100*(r_del-r_keep)))
    rows.sort(key=lambda r:-r['nonreversals_if_deleted'])
    prior_count=0
    for i,r in enumerate(rows,1):
        r['overall_rank']=1+sum(a['nonreversals_if_deleted']>r['nonreversals_if_deleted'] for a in rows)
        r['domain_rank']=1+sum(a['domain']==r['domain'] and a['nonreversals_if_deleted']>r['nonreversals_if_deleted'] for a in rows)
        if r['prior_six']:prior_count+=1
        print(i,r['domain_rank'],r['domain'],r['question'],r['prior_six'],r['nonreversals_if_deleted'],
              *(round(r[k],4) for k in ('pct_question_deleted_among_nonreversals','pct_nonreversal_if_deleted','pct_nonreversal_if_kept','difference_pp')))
    assert prior_count==6 and len(rows)==40 and all(r['all_if_deleted']==194940 and r['all_if_kept']==1104660 for r in rows)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),dialect='excel-tab')
        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    main()

