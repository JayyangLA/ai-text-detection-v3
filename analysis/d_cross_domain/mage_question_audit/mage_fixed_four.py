"""Enumerate the final ASQA and LFRQA deletions after four prespecified question deletions."""
import sys
import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path
from bisect import bisect_left, bisect_right

def main():
    source, output = map(Path, sys.argv[1:])
    sys.path.insert(0, str(source/'mage_question_audit'))
    from mage_question_deletion import auc
    from mage_two_question_nonreversal import TARGETS
    from mage_exhaustive_drop3 import margin_numerator
    design = json.loads((source/'design.json').read_text('utf8'))
    rows = json.loads((source/'mage_length_check.json').read_text('utf8'))['rows']
    qwen, deepseek = design['models']
    assert qwen.startswith('qwen') and deepseek.startswith('deepseek')
    names = design['questions']
    fixed = {'ASQA': {TARGETS['ASQA'], '-4465070934230250382'},
             'LFRQA': {TARGETS['LFRQA'], 'technology-forum-test-12'}}
    candidates, cells = {}, {}
    for domain in fixed:
        candidates[domain] = [i for i in design['domain_ids'][domain] if i not in fixed[domain]]
        assert len(candidates[domain]) == 18
        for extra in candidates[domain]:
            kept = [r for r in rows if r['domain']==domain and r['task_id'] not in fixed[domain]|{extra}]
            assert len(kept) == 85 and len({r['task_id'] for r in kept}) == 17
            for view in ('primary','matched'):
                human = sorted(r[view] for r in kept if r['model']=='human')
                for model in design['models']:
                    ai = [r[view] for r in kept if r['model']==model]
                    assert len(ai) == 34 and len(human) == 17
                    score = auc(human, ai)
                    assert score * (2*len(ai)*len(human)) == sum(bisect_left(human,v)+bisect_right(human,v) for v in ai)
                    cells[domain,extra,view,model] = score
    result = []
    for a,l in product(candidates['ASQA'], candidates['LFRQA']):
        row = dict(asqa_id=a, asqa_question=names[a], lfrqa_id=l, lfrqa_question=names[l])
        margins = []
        for view in ('primary','matched'):
            aq,ad,lq,ld = [cells[d,i,view,m] for d,i in [('ASQA',a),('LFRQA',l)] for m in (qwen,deepseek)]
            domain = (lq+ld-aq-ad)/2
            generator = (ad+ld-aq-lq)/2
            k = abs(generator)-abs(domain)
            assert 2*k == margin_numerator([aq,ad,lq,ld])
            margins.append((k>0)-(k<0))
            row.update({view+'_domain':float(domain),view+'_generator':float(generator),view+'_K':float(k)})
        p,m = margins
        if not p or not m: outcome='tie'
        else: outcome={(1,-1):'original_reversal',(1,1):'both_generator',(-1,-1):'both_domain',(-1,1):'opposite_reversal'}[p,m]
        row['outcome'] = outcome
        result.append(row)
    assert len(result)==324
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys(),dialect='excel-tab')
        writer.writeheader()
        writer.writerows(result)
    print(Counter(r['outcome'] for r in result))
    for r in result:
        if r['outcome'] != 'both_generator': print(r['asqa_question'], '|', r['lfrqa_question'], '|',r['outcome'],round(r['primary_K'],6),round(r['matched_K'],6))
if __name__=='__main__':
    main()

