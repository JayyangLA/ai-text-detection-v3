from prepare import EXPANSION, TRANSFER, read_json
from freeze_retrieval import freeze


if __name__ == '__main__':
    manifest = read_json(EXPANSION / 'data/design.json')
    freeze(manifest['questions']['LFRQA'], TRANSFER / 'data', EXPANSION / 'data/lfrqa_retrieval.json')
