"""MAGE sensitivity on the same 20 reference questions before and after equalizing prefixes."""
from score import HERE,ROOT,read_json,atomic_json,runtime,load_config,load_view_tokenizer,file_sha
from analysis import auc
import numpy as np

def main():
    design=read_json(HERE/'design.json')
    rows=read_json(HERE/'scores.json')['rows']
    cfg=load_config(); torch=runtime(cfg); gpt=load_view_tokenizer(cfg)
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    path=ROOT.parent/'shared_models/mage_0d82ca0'
    assert file_sha(path/'pytorch_model.bin')=='faa61e5c1947367058280e5317b32fbf7b6335e7f4c12c34b4f34c83ad56b359'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).float().eval().to('cuda')
    subset=[]
    for dom,ids in design['domain_ids'].items():
        for i in ids:
            group=[x for x in rows if x['domain']==dom and x['task_id']==i and x['split']=='test']
            assert len(group)==5
            tokens=[gpt.encode(x['text'],add_special_tokens=False) for x in group]
            n=min(128,*map(len,tokens))
            assert n>=16
            strings=[gpt.decode(t[:n],clean_up_tokenization_spaces=False) for t in tokens]
            with torch.inference_mode():
                probs=model(**tok(strings,padding=True,return_tensors='pt').to('cuda')).logits.softmax(-1)[:,0].tolist()
            for x,p in zip(group,probs):
                subset.append(dict(domain=dom,task_id=i,model=x['model'],seed=x['seed'],n=n,
                    primary=x['scores']['mage'],matched=p))
    res={}
    for dom in design['domain_ids']:
        res[dom]={}
        for g in design['models']:
            res[dom][g]={}
            for v in ['primary','matched']:
                values=lambda model:[x[v] for x in subset if x['domain']==dom and x['model']==model]
                res[dom][g][v]=auc(values('human'),values(g))
    atomic_json(HERE/'mage_length_check.json',dict(auroc=res,rows=subset))
    print(res)

if __name__=='__main__':main()
