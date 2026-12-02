"""Historical tokenizer used by the B3 BM25 retrieval snapshots."""
import re


def tokenize_zh(text: str) -> list:
    """中文 bigram 分词。

    例：'机器学习' -> ['机器', '器学', '学习']
    英文/数字按连续字母数字序列切词（先转小写）。
    """
    text = text.lower()
    tokens = []
    for i in range(len(text) - 1):
        a, b = text[i], text[i + 1]
        if "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff":
            tokens.append(a + b)
    tokens += re.findall(r"[a-z0-9]+", text)
    return tokens
