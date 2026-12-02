"""Score 120 new answers and LFRQA human references, reusing the frozen ASQA scores."""
import sys
import gc
import math
import hashlib
from pathlib import Path
import json
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'source'))
from project import load_config, registry, read_json, atomic_json, file_sha
from native_backends import load_view_tokenizer, make_backend, runtime

def main():
    d=read_json(HERE/'design.json')
    b=read_json(ROOT/'runs/test20_two_seeds/scores.json')
    mg=read_json(ROOT/'analysis/mage_test20/scores.json')
    assert mg['input_payload_sha256']==b['payload_sha256']
    gen={(x['task_id'],x['seed']):x for x in read_json(ROOT/'runs/test20_two_seeds/outputs.json') if x['condition']=='D'}
    old={}
    rows=[]
    for x in b['rows']:
        if x['split']=='dev' or x['condition'] not in ('human','D'):continue
        v=x['views']['primary'];key=v['text_sha256']
        original=dict(v['scores'],mage=mg['predictions'][key]['machine_probability'])
        if x['label']:
            assert gen[x['task_id'],x['seed']]['final_text']==x['final_text']
        rows.append(dict(domain='ASQA',model=d['models'][0] if x['label'] else 'human',task_id=x['task_id'],
                         seed=x['seed'],split=x['split'],text=x['final_text'],view=v['observed_text'],scores=original))
        old[key]=original
    assert len(rows)==240
    cfg=load_config()
    tok=load_view_tokenizer(cfg)
    def add(domain,model,i,seed,split,text):
        tokens=tok.encode(text,add_special_tokens=False)
        assert len(tokens)>=16,(domain,i,len(tokens))
        view=tok.decode(tokens[:128],clean_up_tokenization_spaces=False)
        rows.append(dict(domain=domain,model=model,task_id=i,seed=seed,split=split,text=text,view=view,scores={}))
    tech={x['qid']:x for x in map(json.loads,(HERE/'technology.jsonl').read_text('utf8').splitlines())}
    for split,ids in [('calibration',d['tech_cal']),('test',d['tech_test'])]:
        for i in ids:add('LFRQA','human',i,None,split,tech[i]['answer'].strip())
    new=[read_json(f) for f in (HERE/'responses').glob('*.json')]
    expected={(dom,model,i,z) for dom,ids in d['domain_ids'].items() for i in ids for model in d['models'] for z in d['seeds'] if (dom,model)!=('ASQA',d['models'][0])}
    assert len(new)==120 and {(x['domain'],x['model'],x['task_id'],x['seed']) for x in new}==expected
    for x in new:
        add(x['domain'],x['model'],x['task_id'],x['seed'],'test',x['response']['choices'][0]['message']['content'])
    refs=[x for x in rows if x['scores']]
    anchor=next(x for x in refs if x['model']!='human')
    newrows=[x for x in rows if not x['scores']]
    texts=list(dict.fromkeys([anchor['view']]+[x['view'] for x in newrows]))
    for name,spec in registry(cfg).items():
        backend=make_backend(spec,cfg)
        try:scores={t:backend.score(t)['score'] for t in texts}
        finally:backend.close()
        assert abs(scores[anchor['view']]-anchor['scores'][name])<1e-5
        for row in newrows:row['scores'][name]=scores[row['view']]
        print(name,'complete',flush=True)
    torch=runtime(cfg)
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    path=ROOT.parent/'shared_models/mage_0d82ca0'
    assert file_sha(path/'pytorch_model.bin')==mg['weight_sha256']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).float().eval().to('cuda')
    cache={}
    with torch.inference_mode():
        for j in range(0,len(texts),4):
            block=texts[j:j+4]
            inputs=tokenizer(block,padding=True,return_tensors='pt').to('cuda')
            cache.update(zip(block,model(**inputs).logits.softmax(-1)[:,0].tolist()))
    assert abs(cache[anchor['view']]-anchor['scores']['mage'])<1e-5
    for row in newrows:row['scores']['mage']=cache[row['view']]
    assert len(rows)==560 and all(len(x['scores'])==6 and all(math.isfinite(v) for v in x['scores'].values()) for x in rows)
    atomic_json(HERE/'scores.json',dict(rows=rows,source_bundle_sha256=b['payload_sha256'],mage_revision=mg['revision'],view='primary',design_sha256=file_sha(HERE/'design.json')))

if __name__=='__main__':main()
