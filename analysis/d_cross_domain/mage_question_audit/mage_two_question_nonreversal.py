"""Exact four-way comparison for the screenshot and Toy Story questions in the archived MAGE audit."""
import argparse
import csv
import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

TARGETS = {'ASQA': '8374920161078411955', 'LFRQA': 'technology-forum-test-1764'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit = args.source/'mage_question_audit'
    sys.path.insert(0, str(audit))
    from mage_exhaustive_drop3 import VIEWS, DOMAINS, cell_numerators, margin_numerator
    design = json.loads((args.source/'design.json').read_text('utf8'))
    scores = {(r['domain'], r['task_id'], r['model'], r['seed']): r for r in
              json.loads((args.source/'mage_length_check.json').read_text('utf8'))['rows']}
    triples = list(combinations(range(20), 3))
    kept = np.ones((len(triples), 20), dtype=np.int64)
    for j, triple in enumerate(triples):
        kept[j, list(triple)] = 0
    margins = {}
    for view in VIEWS:
        cells = []
        for domain in DOMAINS:
            for model in design['models']:
                counts = cell_numerators(scores, domain, design['domain_ids'][domain], model, design['seeds'], view, kept)
                cells.append(counts[:, None] if domain == 'ASQA' else counts[None, :])
        margins[view] = margin_numerator(cells)
    primary, matched = margins['primary'], margins['matched']
    exhaustive = json.loads((audit/'mage_exhaustive_drop3.json').read_text('utf8'))
    for pair, count in exhaustive['sign_counts_primary_matched'].items():
        a, b = map(int, pair.split(','))
        assert np.count_nonzero((np.sign(primary)==a) & (np.sign(matched)==b)) == count
    assert not np.any((primary<0) & (matched>0))
    dropped = {d:kept[:, design['domain_ids'][d].index(q)] == 0 for d,q in TARGETS.items()}
    rows = []
    for screenshot, toy in product((True, False), repeat=2):
        subset = np.ix_(dropped['ASQA']==toy, dropped['LFRQA']==screenshot)
        p, m = primary[subset], matched[subset]
        gen = int(np.count_nonzero((p>0) & (m>0)))
        dom = int(np.count_nonzero((p<0) & (m<0)))
        tie = int(np.count_nonzero((p==0) | (m==0)))
        original = int(np.count_nonzero((p>0) & (m<0)))
        no_flip = gen+dom+tie
        assert no_flip+original==p.size
        rows.append(dict(screenshot_deleted=screenshot,toy_story_deleted=toy,total=p.size,
                         nonreversals=no_flip,pct_nonreversals=100*no_flip/p.size,
                         both_generator=gen,both_domain=dom,ties=tie,original_reversal=original))
    with (audit/'mage_question_nonreversal.tsv').open(encoding='utf-8-sig') as f:
        previous = {r['question_id']:r for r in csv.DictReader(f,delimiter='\t')}
    for domain, label in [('ASQA','toy_story_deleted'), ('LFRQA','screenshot_deleted')]:
        for flag, status in [(True,'deleted'), (False,'kept')]:
            group = [r for r in rows if r[label]==flag]
            old = previous[TARGETS[domain]]
            assert sum(r['nonreversals'] for r in group) == int(old['nonreversals_if_'+status])
            assert sum(r['total'] for r in group) == int(old['all_if_'+status])
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),dialect='excel-tab')
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, [round(100*row[t]/row['total'],4) for t in ('both_generator','both_domain','ties')])
if __name__ == '__main__':
    main()

