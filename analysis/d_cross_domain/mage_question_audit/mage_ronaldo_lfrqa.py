import csv, json, sys
from pathlib import Path

base, out = map(Path, sys.argv[1:])
audit = base / 'mage_question_audit'
def read_tsv(name):
    with (audit / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def write_tsv(name, rows):
    with (out / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), dialect='excel-tab')
        writer.writeheader()
        writer.writerows(rows)

design = json.loads((base / 'design.json').read_text(encoding='utf-8'))
qwen, ds = design['models']
seeds = design['seeds']
ref = {r['lfrqa_id']: r for r in read_tsv('mage_fixed_four.tsv') if r['asqa_id'] == '-5915617794689671991'}
ids = set(ref)
asqa = set(design['domain_ids']['ASQA']) - {'-5915617794689671991', '8374920161078411955', '-4465070934230250382'}
assert len(ids) == 18 and len(asqa) == 17 and list(seeds) == [1729, 2718]
data = json.loads((base / 'mage_length_check.json').read_text(encoding='utf-8'))['rows']
score = {(r['task_id'], r['model'], r['seed']): r['matched'] for r in data}
def wins(i, j, model, seed):
    ai, human = score[i, model, seed], score[j, 'human', None]
    return (ai > human) + 0.5 * (ai == human)

def count(aids, hids, model, seed_list):
    return sum(wins(i, j, model, seed) for i in aids for j in hids for seed in seed_list)

baseline = count(asqa, asqa, ds, seeds)
assert baseline == 320
denom = 2 * 17**2
rank = []
for i, r in ref.items():
    kept = ids - {i}
    w = count(kept, kept, qwen, seeds)
    k = (w - baseline) / denom
    assert float(r['primary_K']) > 0 and abs(k - float(r['matched_K'])) < 1e-14
    rank.append(dict(id=i, question=r['lfrqa_question'], wins=w, margin=w-baseline, K=k, result='reversal' if k<0 else 'tie' if k==0 else 'both_generator'))
rank.sort(key=lambda r: (r['wins'], r['id']))
tie, = [r['id'] for r in rank if r['result'] == 'tie']
def parts(i, common):
    return [count([i], common, qwen, [s]) for s in seeds] + [count(common, [i], qwen, seeds), count([i], [i], qwen, seeds)]
details = []
for r in rank:
    i = r['id']
    print(i, r['question'], r['wins'], r['margin'], format(r['K'], '+.6f'))
    if i == tie: continue
    common = ids - {i, tie}
    left, right = parts(tie, common), parts(i, common)
    common_wins = count(common, common, qwen, seeds)
    assert len(common)==16 and common_wins + sum(left) == r['wins'] and common_wins + sum(right) == baseline
    diff = [a-b for a,b in zip(left,right)]
    details.append(dict(removed=i, tie_removed=tie, common_wins=common_wins, **{f'{name}_{part}': values[idx] for name,values in [('keep_tie',left),('keep_candidate',right),('delta',diff)] for idx,part in enumerate(['q1729','q2718','common_ai_vs_human','within'])}, delta_total=sum(diff)))
    print('  ', left, right, diff)
write_tsv('mage_ronaldo_lfrqa_rank.tsv',rank)
write_tsv('mage_ronaldo_lfrqa_pair_wins.tsv',details)

