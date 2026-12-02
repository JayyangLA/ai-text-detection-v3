"""Run a paired sensitivity check using ASQA's other human annotation."""
import argparse
import json
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.route / 'source'))
    from project import load_config, registry, read_json, read_jsonl
    from analysis import auc, cutoff
    from native_backends import load_view_tokenizer, make_backend
    config = load_config()
    tokenizer = load_view_tokenizer(config)
    data = read_json(args.route.parent / 'route_b/data/raw/ASQA.json')['dev']
    tasks = read_jsonl(args.route / 'data/tasks.jsonl')
    orig = read_json(args.route / 'runs/test20_two_seeds/scores.json')['rows']
    old = read_json(args.route / 'provenance/primary_frozen_cutoffs.json')['cutoffs']
    selected = []
    for task in tasks:
        if task['split'] not in ('calibration', 'test'):
            continue
        answers = data[task['task_id']]['annotations']
        assert answers[0]['long_answer'].strip() == task['human_text']
        ids = tokenizer.encode(answers[1]['long_answer'].strip(), add_special_tokens=False)
        selected.append(dict(task=task['task_id'], split=task['split'], tokens=len(ids),
                             text=tokenizer.decode(ids[:128], clean_up_tokenization_spaces=False), scores={}))
    result = {'summary': {}, 'excluded_under_16': [r['task'] for r in selected if r['tokens'] < 16]}
    for name, spec in registry(config).items():
        backend = make_backend(spec, config)
        try:
            for row in selected:
                if row['tokens'] >= 16:
                    row['scores'][name] = backend.score(row['text'])['score']
        finally:
            backend.close()
        sign = spec['b21_frozen_sign']
        ai = [sign * r['views']['primary']['scores'][name] for r in orig if r['label'] == 1]
        cal, human = ([sign * r['scores'][name] for r in selected if r['split'] == split and name in r['scores']]
                      for split in ('calibration', 'test'))
        new = cutoff(cal, 0.05)
        old_threshold = old[name]['b21_frozen_compatible']
        result['summary'][name] = dict(cal_n=len(cal), test_n=len(human), frozen_direction_auc=auc(human, ai),
            false_alerts_old_cutoff=sum(x > old_threshold for x in human),
            alternative_calibration_cutoff=new, human_alerts_new_cutoff=sum(x > new for x in human),
            ai_alerts_new_cutoff=sum(x > new for x in ai))
        print(name, result['summary'][name], flush=True)
    result['rows'] = [{k:v for k,v in row.items() if k != 'text'} for row in selected]
    args.output.write_text(json.dumps(result, indent=2), encoding='utf8')

if __name__ == '__main__':
    main()

