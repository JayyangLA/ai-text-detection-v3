"""Score a fixed external control with the exact local B3 backends. Run with --route and --xsum."""
import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--xsum', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.route / 'source'))
    from project import load_config, registry, file_sha
    from native_backends import load_view_tokenizer, make_backend
    from analysis import auc, cutoff
    config = load_config()
    tokenizer = load_view_tokenizer(config)
    assert file_sha(args.xsum) == '4440425729c649f0f8077f17ab0203dc99221fcb05bded79b4e4fc8fedd80df4'
    data = json.loads(args.xsum.read_text('utf8'))
    assert len(data['original']) == len(data['sampled']) == 150
    order = sorted(range(150), key=lambda i: hashlib.sha256(f'B3-xsum-check-v1|{i}'.encode()).digest())
    split_ids = {'calibration': order[:75], 'test': order[75:]}
    texts = []
    for split, ids in split_ids.items():
        for i in ids:
            for field in (['original'] if split == 'calibration' else ['original', 'sampled']):
                ids_for_text = tokenizer.encode(data[field][i], add_special_tokens=False)[:128]
                texts.append((split, i, field, tokenizer.decode(ids_for_text, clean_up_tokenization_spaces=False)))
    previous = json.loads((args.route / 'runs/test20_two_seeds/scores.json').read_text('utf8'))['rows']
    anchors = [next(r for r in previous if r['split'] == split and r['label'] == label)
               for split, label in [('calibration', 0), ('test', 0), ('test', 1)]]
    rows = [dict(split=split, source_id=i, field=field, scores={}) for split, i, field, _ in texts]
    result = {'source_sha256': file_sha(args.xsum), 'cap_gpt2_tokens': 128, 'anchor_ids': [r['sample_id'] for r in anchors],
              'split_ids': split_ids, 'results': {}, 'rows': rows}
    for name, spec in registry(config).items():
        backend = make_backend(spec, config)
        try:
            anchor_errors = [abs(backend.score(r['views']['primary']['observed_text'])['score'] -
                                 r['views']['primary']['scores'][name]) for r in anchors]
            groups = defaultdict(list)
            for row, (split, _, field, text) in zip(rows, texts):
                score = backend.score(text)['score']
                assert math.isfinite(score)
                row['scores'][name] = score
                groups[split, field].append(score)
        finally:
            backend.close()
        threshold = cutoff(groups['calibration', 'original'], 0.05)
        human, machine = groups['test', 'original'], groups['test', 'sampled']
        result['results'][name] = dict(official_auroc=auc(human, machine), threshold=threshold,
            human_alerts=sum(v > threshold for v in human), ai_alerts=sum(v > threshold for v in machine),
            max_anchor_error=max(anchor_errors))
        print(name, result['results'][name], flush=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')

if __name__ == '__main__':
    main()

