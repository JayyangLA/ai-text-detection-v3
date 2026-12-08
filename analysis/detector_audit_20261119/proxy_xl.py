"""Test whether switching the same-model statistical proxy to a cached GPT-2 XL changes V3 ranking."""
import argparse
import json
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('route','model','output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0,str(args.route/'source'))
    from project import load_config, read_json, file_sha
    from native_backends import runtime
    from analysis import auc, cutoff
    torch = runtime(load_config())
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        torch_dtype=torch.float16).eval().to('cuda')
    rows = read_json(args.route/'runs/test20_two_seeds/scores.json')['rows']
    cache = {}
    records = []
    for r in rows:
        if r['split']=='dev':
            continue
        view = r['views']['primary']
        key = view['text_sha256']
        if key not in cache:
            ids = tokenizer.encode(view['observed_text'],add_special_tokens=False,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                lp = model(ids,use_cache=False).logits[:,:-1].float().log_softmax(-1)
                p = lp.exp()
                obs = lp.gather(-1,ids[:,1:,None]).squeeze(-1).double()
                mean = (p*lp).sum(-1).double()
                variance = (p*lp.square()).sum(-1).double()-mean.square()
                cache[key] = ((obs.sum()-mean.sum())/variance.clamp_min(0).sum().sqrt()).item()
        records.append(dict(id=r['sample_id'], split=r['split'], label=r['label'], score=cache[key]))
    def field(split,label):
        return [r['score'] for r in records if r['split']==split and r['label']==label]
    neg,pos = field('test',0),field('test',1)
    threshold = cutoff(field('calibration',0),0.05)
    result = dict(model_path=str(args.model),model_sha256=file_sha(args.model/'model.safetensors'),
        forward_dtype='float16',log_softmax_dtype='float32',official_auroc=auc(neg,pos),
        threshold=threshold, ai_alerts=sum(x>threshold for x in pos),human_alerts=sum(x>threshold for x in neg))
    print(result,flush=True)
    result['rows']=records
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    main()

