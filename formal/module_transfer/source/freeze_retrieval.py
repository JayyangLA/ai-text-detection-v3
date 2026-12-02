"""Freeze BM25 top-3 from the complete LoTTE technology/test collection."""
import hashlib
import heapq
import math
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from generate import D_ONLY, EXPERIMENT, digest, read_json, atomic_json

from retrieval_tokenizer import tokenize_zh

SHARDS = {
    'technology_test_0.parquet': '87fd780f6c0b8b7b3fe58180402184e975ac90b93389b2462288d8c8afc7ced3',
    'technology_test_1.parquet': '5cdf8d5bce3792fea995c5391c4cded5cc6637469cea68bfa4f6da966b3f20f5',
}


def main():
    design = read_json(D_ONLY / 'design.json')
    questions = {i: design['questions'][i] for i in design['domain_ids']['LFRQA']}
    freeze(questions, EXPERIMENT / 'data', EXPERIMENT / 'data/lfrqa_retrieval.json')


def freeze(questions, data, dest):
    queries = {i: Counter(tokenize_zh(q)) for i, q in questions.items()}
    terms = set().union(*queries.values())
    postings = defaultdict(list)
    lengths, texts, seen = [], {}, set()
    hashes = {}
    for filename, expected_sha in SHARDS.items():
        path = data / filename
        with path.open('rb') as fh:
            hashes[path.name] = hashlib.file_digest(fh, 'sha256').hexdigest()
        assert hashes[path.name] == expected_sha, path
        parquet = pq.ParquetFile(path)
        assert {'_id', 'text'} <= set(parquet.schema.names), parquet.schema.names
        for batch in parquet.iter_batches(columns=['_id', 'text']):
            for pid, text in zip(*(col.to_pylist() for col in batch.columns)):
                pid = int(pid)
                assert pid not in seen
                seen.add(pid)
                words = text.split()
                for start in range(0, len(words), 100):
                    chunk = ' '.join(words[start:start + 100])
                    tokens = tokenize_zh(chunk)
                    if not tokens:
                        continue
                    position = len(lengths)
                    lengths.append(len(tokens))
                    counts = Counter(token for token in tokens if token in terms)
                    if counts:
                        texts[position] = (pid, start // 100, chunk)
                        for term, count in counts.items():
                            postings[term].append((position, count))
        print(path.name, len(seen), len(lengths), flush=True)
    assert seen == set(range(638509)), len(seen)
    avgdl = sum(lengths) / len(lengths)
    norm = [1.5 * (0.25 + .75 * n / avgdl) for n in lengths]
    output = {}
    for qid, query in queries.items():
        scores = Counter()
        for term, repeat in query.items():
            docs = postings[term]
            idf = math.log((len(lengths) - len(docs) + .5) / (len(docs) + .5) + 1)
            for position, count in docs:
                scores[position] += repeat * idf * count * 2.5 / (count + norm[position])
        ranked = heapq.nsmallest(3, scores, key=lambda pos: (-scores[pos], *texts[pos][:2]))
        assert len(ranked) == 3
        output[qid] = []
        for rank, position in enumerate(ranked, 1):
            pid, chunk_number, text = texts[position]
            output[qid].append(dict(id=f'lotte-tech-test-{pid}-{chunk_number}', title='', text=text,
                                    rank=rank, pid=pid, chunk=chunk_number, bm25_score=scores[position],
                                    text_sha256=digest(text.encode('utf8'))))
    result = dict(collection='LoTTE technology/test', documents=len(seen), indexed_passages=len(lengths),
                  corpus_source='MTEB/LoTTE technology_forum-corpus test shards',
                  download_origin='https://hf-mirror.com/datasets/mteb/LoTTE',
                  corpus_sha256=hashes, max_whitespace_words=100, k1=1.5, b=.75,
                  tie_break=['numeric_document_id', 'chunk_index'],
                  questions_sha256=digest(questions), passages=output)
    if dest.exists():
        assert read_json(dest) == result
    else:
        atomic_json(dest, result)
    print('Frozen', len(output), 'queries', flush=True)


if __name__ == '__main__':
    main()
