"""Generate only the three missing D cells. Each successful response is checkpointed."""
import os
import sys
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'source'))
from workflow import load_protocol, build_messages, build_payload, read_json, atomic_json
from live_transport import HTTPTransport


def main():
    d=read_json(HERE/'design.json')
    p=load_protocol()
    assert hashlib.sha256((ROOT/'source/protocol.json').read_bytes()).hexdigest()==d['protocol_sha256']
    output=HERE/'responses'
    output.mkdir(exist_ok=True)
    transport=HTTPTransport(p['model']['base_url'],os.environ[p['model']['api_key_env']])
    for domain,model in [('ASQA',d['models'][1]),('LFRQA',d['models'][0]),('LFRQA',d['models'][1])]:
        for i in d['domain_ids'][domain]:
            for seed in d['seeds']:
                payload=build_payload(p,'writer',seed,build_messages(p,'writer',d['questions'][i],[]))
                payload['model']=model
                path=output/f'{domain}_{model}_{i}_{seed}.json'
                if path.exists():
                    assert read_json(path)['payload']==payload
                    continue
                result=transport.send(payload,{})
                assert result['model']==model and result['choices'][0]['message']['content'].strip()
                atomic_json(path,dict(domain=domain,task_id=i,seed=seed,model=model,payload=payload,response=result))
        print(domain,model,'complete',flush=True)


if __name__=='__main__':
    main()
