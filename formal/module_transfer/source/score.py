"""Score new V3 single-module answers and verify archived score compatibility."""
import argparse
import math

from generate import V3, EXPERIMENT, read_json, atomic_json, digest
from project import file_sha, load_config, registry
from native_backends import load_view_tokenizer, make_backend, runtime


def mage_scores(config, texts, weights_sha):
    torch = runtime(config)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    path = V3.parent / 'shared_models/mage_0d82ca0'
    assert file_sha(path / 'pytorch_model.bin') == weights_sha
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    device = config['detection']['device']
    model.float().eval().to(device)
    scores = {}
    with torch.inference_mode():
        for offset in range(0, len(texts), 4):
            block = texts[offset:offset + 4]
            inputs = tokenizer(block, padding=True, return_tensors='pt').to(device)
            scores.update(zip(block, model(**inputs).logits.softmax(-1)[:, 0].tolist()))
    return scores


def main(experiment=EXPERIMENT):
    parser = argparse.ArgumentParser()
    parser.add_argument('detectors', nargs='*')
    args = parser.parse_args()
    config = load_config()
    specifications = registry(config)
    names = args.detectors or ['desklib', 'mage', 'superannotate', 'fast_gpt2', 'roberta', 'radar']
    assert set(names) <= (set(specifications) | {'mage'})
    archive = read_json(V3 / 'runs/test20_two_seeds/scores.json')
    mage = read_json(V3 / 'analysis/mage_test20/scores.json')
    assert mage['input_payload_sha256'] == archive['payload_sha256']
    recorded = next(row['views']['primary'] for row in archive['rows']
                    if row['split'] == 'test' and row['condition'] == 'D')
    anchor = recorded['observed_text']
    anchor_scores = dict(recorded['scores'],
                         mage=mage['predictions'][recorded['text_sha256']]['machine_probability'])
    tokenizer = load_view_tokenizer(config)
    rows = []
    for path in sorted((experiment / 'results/generation').glob('*/*/*/*/output.json')):
        row = read_json(path)
        text = row['final_text']
        assert digest(text.encode('utf8')) == row['text_sha256']
        tokens = tokenizer.encode(text, add_special_tokens=False)
        assert len(tokens) >= config['detection']['minimum_gpt2_tokens'], (path, len(tokens))
        view = tokenizer.decode(tokens[:128], clean_up_tokenization_spaces=False)
        rows.append(dict(**{key: row[key] for key in
                            ('domain', 'model', 'task_id', 'seed', 'condition', 'text_sha256')},
                         primary_text=view, primary_sha256=digest(view.encode('utf8')),
                         full_gpt2_tokens=len(tokens)))
    assert rows
    texts = list(dict.fromkeys([anchor] + [row['primary_text'] for row in rows]))
    for name in names:
        path = experiment / 'results/scores' / f'{name}.json'
        previous = read_json(path) if path.exists() else None
        if previous:
            assert previous['config_sha256'] == file_sha(V3 / 'config.json')
            assert previous['scorer_sha256'] == file_sha(V3 / 'source/native_backends.py')
        known = {row['primary_text']: row['score'] for row in previous['rows']} if previous else {}
        missing = [anchor] + [t for t in texts if t != anchor and t not in known]
        if name == 'mage':
            scored = mage_scores(config, missing, mage['weight_sha256'])
        else:
            backend = make_backend(specifications[name], config)
            try:
                scored = {t: backend.score(t)['score'] for t in missing}
            finally:
                backend.close()
        assert abs(scored[anchor] - anchor_scores[name]) < 1e-5, (name, scored[anchor], anchor_scores[name])
        known.update(scored)
        assert all(math.isfinite(v) for v in known.values())
        atomic_json(path, dict(detector=name, config_sha256=file_sha(V3 / 'config.json'),
                               scorer_sha256=file_sha(V3 / 'source/native_backends.py'),
                               archived_anchor=anchor_scores[name], reproduced_anchor=scored[anchor],
                               rows=[dict(row, score=known[row['primary_text']]) for row in rows]))
        print(name, len(rows), 'scored', flush=True)


if __name__ == '__main__':
    main()
