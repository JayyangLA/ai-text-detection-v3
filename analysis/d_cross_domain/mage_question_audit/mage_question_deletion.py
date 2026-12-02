"""Recompute MAGE's four-cell contrasts from archived scores after dropping question clusters."""
import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

DOMAINS = ('ASQA', 'LFRQA')
VIEWS = ('primary', 'matched')
TOP = {
    'ASQA': ['8450376111876739069', '-4456614433280196572', '-1474157532052413569'],
    'LFRQA': ['technology-search-test-532', 'technology-forum-test-531', 'technology-forum-test-1491'],
}

def auc(humans, answers):
    twice_wins = sum(2 * (a > h) + (a == h) for a in answers for h in humans)
    return Fraction(twice_wins, 2 * len(humans) * len(answers))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    design = json.loads((args.source/'design.json').read_text('utf8'))
    archive = json.loads((args.source/'mage_length_check.json').read_text('utf8'))
    model_q, model_s = design['models']
    assert model_q.startswith('qwen') and model_s.startswith('deepseek')
    scores = {(r['domain'], r['task_id'], r['model'], r['seed']): r for r in archive['rows']}
    expect = {(d, q, m, s) for d in DOMAINS for q in design['domain_ids'][d]
              for m in ('human', model_q, model_s) for s in ([None] if m == 'human' else design['seeds'])}
    assert expect == scores.keys() and len(expect) == len(archive['rows']) == 200
    def evaluate(label, dropped):
        ids = {d: [q for q in design['domain_ids'][d] if (d,q) not in dropped] for d in DOMAINS}
        row = dict(scenario=label,removed_ids=' | '.join(q for _,q in dropped),
                   questions=' | '.join(design['questions'][q] for _,q in dropped),
                   n_ASQA=len(ids['ASQA']), n_LFRQA=len(ids['LFRQA']))
        assert sum(map(len,ids.values())) == 40-len(dropped)
        margins = []
        for view in VIEWS:
            values = []
            for dom in DOMAINS:
                humans = [scores[dom,q,'human',None][view] for q in ids[dom]]
                for model in (model_q, model_s):
                    answers = [scores[dom,q,model,s][view] for q in ids[dom] for s in design['seeds']]
                    value = auc(humans, answers)
                    values.append(value)
                    row[f"{view}_{dom}_{model.split('-')[0]}"] = float(value)
                    if not dropped:
                        assert math.isclose(float(value), archive['auroc'][dom][model][view])
            aq, ass, lq, ls = values
            domain = (lq+ls-aq-ass)/2
            generator = (ass+ls-aq-lq)/2
            margin = abs(generator)-abs(domain)
            margins.append(margin)
            row.update({view+'_domain':float(domain),view+'_generator':float(generator),view+'_K':float(margin)})
        row['matched_minus_primary_K'] = float(margins[1]-margins[0])
        row['original_reversal_survives'] = margins[0]>0 and margins[1]<0
        return row
    as_top=[('ASQA',i) for i in TOP['ASQA']]
    lf_top=[('LFRQA',i) for i in TOP['LFRQA']]
    singles=[evaluate('drop_one_'+d,[(d,q)]) for d in DOMAINS for q in design['domain_ids'][d]]
    grouped=[evaluate(label,drop) for label,drop in [('all',[]),('drop_ASQA_3',as_top),('drop_LFRQA_3',lf_top),('drop_both_6',as_top+lf_top)]]
    reference=json.loads((args.source/'length_contrasts.json').read_text('utf8'))
    for v in VIEWS:
        assert math.isclose(grouped[0][v+'_K'], reference[v]['abs_generator_minus_domain']['estimate'])
    with (args.output/'mage_deletion_results.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=grouped[0].keys(),dialect='excel-tab');w.writeheader();w.writerows(grouped+singles)
    for r in grouped:
        print(r['scenario'],[round(r[v+'_'+m],6) for v in VIEWS for m in ('domain','generator','K')],r['matched_minus_primary_K'])
    for v in VIEWS:
        for fn in (min,max):
            r=fn(singles,key=lambda x:x[v+'_K']);print(v,fn.__name__,r['questions'],r[v+'_K'])
    print('surviving',sum(r['original_reversal_survives'] for r in singles))
    for r in singles:
        if not r['original_reversal_survives']:print('exception',r['questions'],r['primary_K'],r['matched_K'])
if __name__=='__main__':
    main()

