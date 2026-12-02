"""Score archived B3 text views with the pinned MAGE Longformer checkpoint."""
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'source'))
from project import load_config, file_sha, atomic_json, read_json, digest
from native_backends import runtime

MODEL = ROOT.parent / 'shared_models/mage_0d82ca0'
RUN = ROOT / 'runs/test20_two_seeds'
REV = '0d82ca0fdf6ebef5babb813cc11bd8eb2552c846'
SHA = 'faa61e5c1947367058280e5317b32fbf7b6335e7f4c12c34b4f34c83ad56b359'


def main():
    assert file_sha(MODEL / 'pytorch_model.bin') == SHA
    bundle = read_json(RUN / 'scores.json')
    checksum = bundle.pop('payload_sha256')
    assert checksum == digest(bundle) and bundle['generation_rows_verified']
    rows, texts = [], {}
    for row in bundle['rows']:
        if row['split'] not in ('calibration', 'test'):
            continue
        item = {k: row[k] for k in ('sample_id', 'task_id', 'split', 'label', 'condition', 'seed')}
        item['views'] = {}
        for v in ('primary', 'matched'):
            view = row['views'][v]
            if view['status'] != 'success':
                assert v == 'matched' and row['label'] == 0 and row['split'] == 'test'
                continue
            text, key = view['observed_text'], view['text_sha256']
            assert hashlib.sha256(text.encode()).hexdigest() == key
            texts[key] = text
            item['views'][v] = key
        rows.append(item)
    assert len(rows) == 520 and len(set(i['sample_id'] for i in rows)) == 520
    torch = runtime(load_config())
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys'), info
    model.float().eval().to(device)
    keys = list(texts)
    values = {}
    with torch.inference_mode():
        for i in range(0, len(keys), 4):
            batch = keys[i:i+4]
            x = tokenizer([texts[k] for k in batch], padding=True, return_tensors='pt').to(device)
            logits = model(**x).logits
            probs = logits.softmax(-1)[:, 0]
            for key, logit, prob in zip(batch, logits.tolist(), probs.tolist()):
                values[key] = {'logits': logit, 'machine_probability': prob}
    assert len(values) == len(texts)
    # Preserve logits as well as the unrounded class-0 probability.
    atomic_json(OUT / 'scores.json', dict(repo='yaful/MAGE', revision=REV, weight_sha256=SHA,
        input_payload_sha256=checksum, device=device, dtype='float32', ai_class=0,
        input_view='archived observed_text; tokenizer adds model special tokens; no additional truncation',
        loading_notes={k: list(v) for k,v in info.items() if v}, rows=rows, predictions=values))
    print('Scored', len(rows), 'records with', len(values), 'unique views', flush=True)


if __name__ == '__main__':
    main()
