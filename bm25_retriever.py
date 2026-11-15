"""BM25 baseline retriever (owner: B), packaged for api.py.

The tokenizer, InvertedIndex and BM25 classes are copied UNCHANGED from B's
bm25_baseline.ipynb (B verified them against rank_bm25 there). Only the
BM25Retriever wrapper at the bottom is new: it keeps the id mapping and exposes
the interface api.py expects:

    search(query: str, top_k: int) -> list[tuple[str, float]]
    # [(game_id, score), ...], best first, game_id = str(app_id)

Position i in the corpus <-> app_ids[i], so the parquet must be read in file
order (no sorting or filtering before indexing).
"""
import re
import time
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# B's code (unchanged)
# ---------------------------------------------------------------------------
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i if in into is it its itself just me
more most my myself no nor not now of off on once only or other our ours ourselves out over own
s same she should so some such t than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who
whom why will with you your yours yourself yourselves
""".split())

FIELD_LABELS = re.compile(r"\b(?:Title|Genres|Tags|Description|Features):")
WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text):
    """小寫 → 取出單字 → 連字號展開 → 去停用詞"""
    tokens = []
    for word in WORD.findall(text.lower()):
        if "-" in word:
            parts = word.split("-")
            candidates = parts + ["".join(parts)]   # open-world → open, world, openworld
        else:
            candidates = [word]
        tokens.extend(t for t in candidates if t not in STOPWORDS)
    return tokens


def tokenize_doc(doc_text):
    """文件專用：先去掉欄位標籤字再斷詞"""
    return tokenize(FIELD_LABELS.sub(" ", doc_text))


class InvertedIndex:
    def __init__(self, tokenized_docs):
        self.N = len(tokenized_docs)
        self.doc_len = np.array([len(d) for d in tokenized_docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())

        postings = defaultdict(list)                 # term → [(doc_id, tf), ...]
        for doc_id, tokens in enumerate(tokenized_docs):
            for term, tf in Counter(tokens).items():
                postings[term].append((doc_id, tf))

        # 轉成 numpy 陣列，查詢時可以向量化計算
        self.postings = {}
        for term, plist in postings.items():
            ids, tfs = zip(*plist)
            self.postings[term] = (np.array(ids, dtype=np.int32),
                                   np.array(tfs, dtype=np.float64))

    def df(self, term):
        """document frequency：包含該詞的文件數"""
        return len(self.postings[term][0]) if term in self.postings else 0


class BM25:
    def __init__(self, index, k1=1.5, b=0.75):
        self.index, self.k1, self.b = index, k1, b
        N = index.N
        self.idf = {t: float(np.log(1 + (N - len(ids) + 0.5) / (len(ids) + 0.5)))
                    for t, (ids, _) in index.postings.items()}
        # 每份文件的長度正規化項，預先算好
        self.norm = k1 * (1 - b + b * index.doc_len / index.avgdl)

    def get_scores(self, query_tokens, idf=None):
        """回傳長度為 N 的分數陣列。idf 可以換成外部的 IDF 表（驗證用）。"""
        idf = self.idf if idf is None else idf
        scores = np.zeros(self.index.N)
        for term in query_tokens:
            if term not in self.index.postings:
                continue
            ids, tfs = self.index.postings[term]
            scores[ids] += idf[term] * tfs * (self.k1 + 1) / (tfs + self.norm[ids])
        return scores

    def top_k(self, query_tokens, k=10, mask=None):
        """回傳 [(doc_id, score), ...]，依分數由高到低。mask 為布林陣列，用來做條件篩選。"""
        scores = self.get_scores(query_tokens)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        candidates = np.flatnonzero(scores > 0)
        if len(candidates) > k:
            candidates = candidates[np.argpartition(scores[candidates], -k)[-k:]]
        # 同分時以 doc_id 排序，確保結果可重現
        order = np.lexsort((candidates, -scores[candidates]))
        return [(int(i), float(scores[i])) for i in candidates[order]]


# ---------------------------------------------------------------------------
# New: wrapper that api.py calls (maps doc_id -> game_id)
# ---------------------------------------------------------------------------
class BM25Retriever:
    """Build once at startup; read-only afterwards, so it is safe to call from
    several Flask request threads at the same time."""

    def __init__(self, app_ids, doc_texts, k1=1.5, b=0.75):
        t0 = time.perf_counter()
        self.app_ids = [str(a) for a in app_ids]          # position i <-> doc_id i
        if len(self.app_ids) != len(doc_texts):
            raise ValueError("app_ids and doc_texts must have the same length")
        if len(set(self.app_ids)) != len(self.app_ids):
            raise ValueError("app_id must be unique")
        self.index = InvertedIndex([tokenize_doc(t) for t in doc_texts])
        self.bm25 = BM25(self.index, k1=k1, b=b)
        self.build_seconds = time.perf_counter() - t0

    @classmethod
    def from_parquet(cls, path, **kwargs):
        import pandas as pd
        df = pd.read_parquet(path, columns=["app_id", "doc_text"])   # keep file order
        return cls(df["app_id"].tolist(), df["doc_text"].tolist(), **kwargs)

    def search(self, query, top_k=10, mask=None):
        """[(game_id: str, score: float)], best first. Empty list if no query
        term occurs in any document (e.g. the query is only stop words)."""
        hits = self.bm25.top_k(tokenize(query), k=top_k, mask=mask)
        return [(self.app_ids[i], score) for i, score in hits]
