"""Audit sentence-final punctuation deletions and the single-score MAGE counterfactual."""
import csv
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
audit = base / 'mage_question_audit'
with (audit/'mage_samples.tsv').open(encoding='utf-8-sig',newline='') as f:
    samples = list(csv.DictReader(f, delimiter='\t'))
design = json.loads((base/'design.json').read_text(encoding='utf-8'))
archive = json.loads((base/'mage_length_check.json').read_text(encoding='utf-8'))['rows']
scores = {(r['task_id'],r['model'],r['seed']):r for r in archive}
qwen, deepseek = design['models']
memory = 'technology-forum-test-1818'
files = 'technology-forum-test-1676'
target = (memory, qwen, 1729)
def key(r):
    return r['task_id'],r['model'],int(r['seed']) if r['seed'] else None
raw = json.loads((base/'scores.json').read_text(encoding='utf-8'))['rows']
originals = {(r['task_id'],r['model'],r['seed']):r for r in raw if r['split']=='test'}
assert len(samples)==len(scores)==200 and set(map(key,samples))==set(scores)
for r in samples:
    k=key(r)
    assert r['retained'] + r['removed_from_primary'] == originals[k]['view']
    assert all(float(r[v+'_score'])==scores[k][v] for v in ['primary','matched'])
changed=[r for r in samples if int(r['matched_tokens']) < int(r['primary_tokens'])]
punct=[r for r in changed if r['removed_from_primary'].strip() and all(ch.isspace() or not ch.isalnum() for ch in r['removed_from_primary'])]
one_token=[r for r in changed if int(r['primary_tokens'])-int(r['matched_tokens'])==1]
assert list(map(key,punct))==list(map(key,one_token))==[target]
assert punct[0]['removed_from_primary']=='.' and originals[target]['text']==originals[target]['view']
print('ALL SHORTENED PUNCT ONE_TOKEN',len(samples),len(changed),len(punct),len(one_token))
asqa=set(design['domain_ids']['ASQA'])-{'8374920161078411955','-4465070934230250382','-5915617794689671991'}
lfr=set(design['domain_ids']['LFRQA'])-{'technology-forum-test-1764','technology-forum-test-12'}
def win(a,h):
    return (a>h)+.5*(a==h)
def count(ids,model,view,restore):
    return sum(win(scores[k]['primary' if restore and k==target else view],scores[j,'human',None][view]) for i in ids for seed in design['seeds'] for k in [(i,model,seed)] for j in ids)
def get_stats(deleted,view,restore=False):
    l=lfr-{deleted}
    assert len(l)==len(asqa)==17
    a,b,c,d=[count(ids,m,view,restore) for ids in (asqa,l) for m in (qwen,deepseek)]
    domain=(c+d-a-b)/1156
    generator=(b+d-a-c)/1156
    return c,abs(generator)-abs(domain)
with (audit/'mage_fixed_four.tsv').open(encoding='utf-8-sig',newline='') as f:
    prior={r['lfrqa_id']:r for r in csv.DictReader(f,delimiter='\t') if r['asqa_id']=='-5915617794689671991'}
for deletion in (memory,files):
    primary=get_stats(deletion,'primary')
    matched=get_stats(deletion,'matched')
    restore=get_stats(deletion,'matched',True)
    for name,case in [('primary',primary),('matched',matched)]:
        assert abs(case[1]-float(prior[deletion][name+'_K']))<1e-12
    assert abs(restore[1]-(restore[0]-320)/578)<1e-12
    print(deletion,'primary matched restore',primary,matched,restore,'delta',restore[1]-matched[1])
for pool,ids in [('all',design['domain_ids']['LFRQA']),('fixed',lfr),('file omitted',lfr-{files}),('16 common',lfr-{memory,files})]:
    print(pool, [sum(win(scores[target][a],scores[j,'human',None][h]) for j in ids) for a,h in [('primary','primary'),('primary','matched'),('matched','matched')]])
for j in sorted(lfr-{files}):
    def w(a,h):return win(scores[target][a],scores[j,'human',None][h])
    if w('primary','primary')==w('matched','matched') and w('matched','matched')!=w('primary','matched'):
        print('extra',design['questions'][j],scores[j,'human',None]['primary'],scores[j,'human',None]['matched'])

