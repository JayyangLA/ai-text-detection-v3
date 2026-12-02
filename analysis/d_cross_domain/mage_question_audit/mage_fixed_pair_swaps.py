"""Enumerate two more deletions per domain and count same-domain one-question swaps."""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('outdir',type=Path)
    args=parser.parse_args()
    audit=args.source/'mage_question_audit'
    sys.path.insert(0,str(audit))
    from mage_exhaustive_drop3 import DOMAINS,VIEWS,cell_numerators,margin_numerator
    from mage_two_question_nonreversal import TARGETS
    design=json.loads((args.source/'design.json').read_text('utf8'))
    archive=json.loads((args.source/'mage_length_check.json').read_text('utf8'))
    scores={(r['domain'],r['task_id'],r['model'],r['seed']):r for r in archive['rows']}
    pairs={}
    keep={}
    for d in DOMAINS:
        ids=design['domain_ids'][d]
        fixed=TARGETS[d]
        pairs[d]=list(combinations([q for q in ids if q!=fixed],2))
        keep[d]=np.array([[int(i!=fixed and i not in pair) for i in ids] for pair in pairs[d]])
        assert np.all(keep[d].sum(axis=1)==17)
    gaps=[]
    scale=2*2*34*17
    for view in VIEWS:
        cells=[]
        for d in DOMAINS:
            for model in design['models']:
                count=cell_numerators(scores,d,design['domain_ids'][d],model,design['seeds'],view,keep[d])
                cells.append(count[:,None] if d=='ASQA' else count[None,:])
        gaps.append(margin_numerator(cells))
    p,m=gaps
    rev=(p>0)&(m<0)
    gen=(p>0)&(m>0)
    tie=(p==0)|(m==0)
    assert (int(rev.sum()),int(gen.sum()),int(tie.sum()))==(18589,10535,117)
    assert np.all(rev|gen|tie)
    results=[]
    cases={}
    for d in DOMAINS:
        other=next(v for v in DOMAINS if v!=d)
        def orient(array):
            return array if d=='ASQA' else array.T
        g,r,t=map(orient,(gen,rev,tie))
        pv,mv=map(orient,(p,m))
        pair_list=pairs[d]
        examples={}
        for q in design['domain_ids'][d]:
            if q==TARGETS[d]:
                continue
            new_mask=np.array([q in u for u in pair_list])
            new_total=int(g[new_mask].size)
            old_total=int(g[~new_mask].size)
            new_success=int(g[new_mask].sum())
            old_success=int(g[~new_mask].sum())
            swaps=eligible=flips=back=0
            closest=None
            # Each original deletion pair absent q has two edges adding q, keeping its other member fixed.
            # Select illustrative crossings near the median matched margin of each outcome in this stratum.
            before_center=np.median(mv[(~new_mask[:,None])&r])
            after_center=np.median(mv[new_mask[:,None]&g]) if new_success else 0
            for i in np.flatnonzero(new_mask):
                shared=next(v for v in pair_list[i] if v!=q)
                old_indices=[j for j in np.flatnonzero(~new_mask) if shared in pair_list[j]]
                assert len(old_indices)==17
                before_r=r[old_indices]
                success=before_r & g[i]
                eligible+=int(before_r.sum())
                flips+=int(success.sum())
                back+=int((g[old_indices]&r[i]).sum())
                swaps+=success.size
                coords=np.argwhere(success)
                if not len(coords): continue
                oj,k=coords.T
                js=np.array(old_indices)[oj]
                dist=abs(mv[js,k]-before_center)+abs(mv[i,k]-after_center)
                f=int(dist.argmin())
                criterion=float(dist[f])
                if closest is None or criterion<closest[0]:
                    j=int(js[f]);h=int(k[f])
                    replaced=next(v for v in pair_list[j] if v!=shared)
                    keys=[shared,*pairs[other][h],replaced,q]
                    closest=(criterion,dict(domain=d,common_additional=keys[:3],removed_before=replaced,removed_after=q,
                        question_text={v:design['questions'][v] for v in keys},
                        K_before=[pv[j,h]/scale,mv[j,h]/scale],K_after=[pv[i,h]/scale,mv[i,h]/scale]))
            assert swaps==2*old_total==17*new_total and eligible==2*int(r[~new_mask].sum())
            row=dict(domain=d,id=q,question=design['questions'][q],deleted_n=new_total,kept_n=old_total,
                     generator_both_if_deleted=new_success,generator_both_if_kept=old_success,
                     ties_if_deleted=int(t[new_mask].sum()),ties_if_kept=int(t[~new_mask].sum()),
                     reversed_if_deleted=int(r[new_mask].sum()),reversed_if_kept=int(r[~new_mask].sum()),
                     deleted_pct=100*new_success/new_total,kept_pct=100*old_success/old_total,
                     diff_pp=100*(new_success/new_total-old_success/old_total),
                     same_domain_swaps=swaps,from_reversal=eligible,reversal_to_generator=flips,
                     pct_from_reversal=100*flips/eligible,generator_to_reversal=back)
            results.append(row)
            if closest:
                examples[q]=closest[1]
        winner=max((a for a in results if a['domain']==d),key=lambda a:a['diff_pp'])
        cases[d]=examples[winner['id']]
    results.sort(key=lambda a:-a['diff_pp'])
    assert len(results)==38 and sum(r['generator_both_if_deleted'] for r in results)==4*int(gen.sum())
    with (args.outdir/'mage_fixed_pair_swaps.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys(),dialect='excel-tab')
        w.writeheader()
        w.writerows(results)
    (args.outdir/'mage_fixed_pair_examples.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False),encoding='utf8')
    for a in results[:10]:
        print(a['question'],*[round(a[k],3) for k in ('deleted_pct','kept_pct','diff_pp','pct_from_reversal','reversal_to_generator','from_reversal')])
    print('highest conversion',max(results,key=lambda a:a['pct_from_reversal'])['question'])
    print('lowest',results[-1]['question'],results[-1]['deleted_pct'],results[-1]['kept_pct'])
    print(json.dumps(cases,indent=1,ensure_ascii=False))
if __name__=='__main__':
    main()

