"""Exhaustive paired deletion of three questions per domain from archived MAGE scores."""
import argparse
import csv
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np

DOMAINS = ('ASQA', 'LFRQA')
VIEWS = ('primary', 'matched')

def cell_numerators(scores, domain, ids, model, seeds, view, kept):
    human = np.array([scores[domain, i, 'human', None][view] for i in ids])
    ai = np.array([[scores[domain, i, model, s][view] for s in seeds] for i in ids])
    # One row per AI question, one column per human question, two seeds per row.
    twice_wins = (2*(ai[:,:,None] > human) + (ai[:,:,None] == human)).sum(axis=1)
    return (kept @ twice_wins * kept).sum(axis=1)

def margin_numerator(cells):
    aq, ads, lq, lds = cells
    return abs(ads+lds-aq-lq) - abs(lq+lds-aq-ads)

def rank(values, target):
    better = int(np.count_nonzero(values < target))
    equal = int(np.count_nonzero(values == target))
    return dict(total=values.size, strictly_smaller_swing=better, equal_swing=equal,
                rank_first=better+1, rank_last=better+equal, at_least_as_much_percent=(better+equal)*100/values.size)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    design=json.loads((args.source/'design.json').read_text('utf8'))
    rows=json.loads((args.source/'mage_length_check.json').read_text('utf8'))['rows']
    scores={(r['domain'],r['task_id'],r['model'],r['seed']):r for r in rows}
    with (args.source/'mage_question_audit/mage_deletion_results.tsv').open(encoding='utf-8-sig') as f:
        previous={r['scenario']:r for r in csv.DictReader(f,delimiter='\t') if not r['scenario'].startswith('drop_one')}
    models=design['models']
    seeds=design['seeds']
    assert len(scores)==len(rows)==200 and len(seeds)==2 and models[0].startswith('qwen') and models[1].startswith('deepseek')
    triples=list(combinations(range(20),3))
    keep=np.ones((len(triples),20),dtype=np.int64)
    for row,remove in enumerate(triples):
        keep[row,list(remove)]=0
    assert np.all(keep.sum(axis=1)==17)
    chosen_ids=set(previous['drop_both_6']['removed_ids'].split(' | '))
    chosen=[]
    for domain in DOMAINS:
        ids=design['domain_ids'][domain]
        assert len(ids)==len(set(ids))==20
        chosen.append(triples.index(tuple(i for i,q in enumerate(ids) if q in chosen_ids)))
    denominator=2 * 2 * (17*len(seeds)) * 17  # mean contrasts, half-credit for ties, pairs per cell
    margins={}
    full_margins={}
    for view in VIEWS:
        tables=[]
        all_cells=[]
        for domain in DOMAINS:
            ids=design['domain_ids'][domain]
            for model in models:
                nums=cell_numerators(scores,domain,ids,model,seeds,view,keep)
                tables.append(nums[:,None] if domain=='ASQA' else nums[None,:])
                all_cells.append(int(cell_numerators(scores,domain,ids,model,seeds,view,np.ones((1,20),dtype=np.int64))[0]))
                # Cross-check every cell's subset numerator against direct independent rank counts.
                for ix,kept in enumerate(keep):
                    subset=[q for q,yes in zip(ids,kept) if yes]
                    h=np.sort([scores[domain,q,'human',None][view] for q in subset])
                    a=[scores[domain,q,model,s][view] for q in subset for s in seeds]
                    assert nums[ix]==(np.searchsorted(h,a,side='left')+np.searchsorted(h,a,side='right')).sum()
        margins[view]=margin_numerator(tables)
        full_margins[view]=Fraction(margin_numerator(all_cells),4*40*20)
        assert np.isclose(float(full_margins[view]),float(previous['all'][view+'_K']))
        assert np.isclose(margins[view][tuple(chosen)]/denominator,float(previous['drop_both_6'][view+'_K']))
    p,m=margins['primary'],margins['matched']
    original=(p>0)&(m<0)
    swing=np.abs(p-m)
    target=int(swing[tuple(chosen)])
    baseline=abs(full_margins['primary']-full_margins['matched'])
    swing_reduction=1-(swing/denominator)/float(baseline)
    counts={f'{a},{b}':int(np.count_nonzero((np.sign(p)==a)&(np.sign(m)==b))) for a in [-1,0,1] for b in [-1,0,1]}
    result=dict(combinations=swing.size, per_domain=len(triples), sign_counts_primary_matched=counts,
                strict_original_reversal=int(original.sum()), strict_original_reversal_percent=float(original.mean()*100),
                strict_opposite_reversal=counts['-1,1'],
                ties_either_view=int(np.count_nonzero((p==0)|(m==0))), baseline_swing=float(baseline),
                targeted_swing=target/denominator,targeted_reduction=float(swing_reduction[tuple(chosen)]),
                targeted_ids=sorted(chosen_ids),rank_over_all=rank(swing,target),
                rank_among_original_reversals=rank(swing[original],target),
                shrink_fraction_quantiles={str(k):float(np.quantile(swing_reduction,k)) for k in [.025,.25,.5,.75,.975]},
                validation='All 9120 domain/model/view/subset AUROCs checked by independent sorted rank counting; baseline and targeted K checked in both views.')
    assert sum(counts.values())==1140**2==swing.size
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()

