"""C: SBERT + FAISS retriever. Same interface as api.py's retrieve_bm25:
    retriever(query: str, top_k: int) -> [(game_id: str, score: float)], best first.

Usage in api.py (see TODO(C) / TODO(D); api.py loads it once at startup, with a mock fallback):
    from sbert.sbert_retriever import SbertRetriever
    SBERT = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",
                           "data/index/sbert/games.faiss",
                           "data/index/sbert/app_ids.npy")
    SBERT("relaxing open-world game", 5)    # -> [("123456", 0.62), ...]  (game_id str, cosine score)
    # D's fine-tuned model: same class, different model path + index folder (data/index/sbert_ft/).

If faiss cannot be imported (Windows Application Control blocks its DLL), SbertRetriever falls back to an
exact numpy search over emb.npy (same folder as games.faiss): same results, no faiss needed.

Build an index (run from the repo root, on Colab if possible; use the SAME model that will encode queries):
    python sbert/sbert_retriever.py --parquet data/games_clean.parquet \
        --model sentence-transformers/all-MiniLM-L6-v2 --out data/index/sbert
"""
import argparse
import datetime
import json
import threading
import time
from pathlib import Path

import numpy as np


class _NumpyFlatIP:
    """Exact inner-product search over the stored vectors: the same result as faiss.IndexFlatIP
    (which is also brute force). Used ONLY when faiss cannot be imported, e.g. a Windows
    Application Control policy blocks faiss's DLL ("DLL load failed ... _swigfaiss")."""

    def __init__(self, emb):
        self.emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.ntotal, self.d = self.emb.shape

    def search(self, q, k):
        scores = self.emb @ q[0]
        k = min(k, self.ntotal)
        idx = np.argpartition(-scores, k - 1)[:k] if k < self.ntotal else np.arange(self.ntotal)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return scores[idx][None, :], idx[None, :]

    def reconstruct(self, i):
        return self.emb[i]


class SbertRetriever:
    def __init__(self, model_name_or_path, index_path, ids_path, device=None):
        # heavy imports live here (not at module top) so `import sbert_retriever` never fails by itself;
        # a missing package shows up as ImportError when api.py constructs the retriever.
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(str(model_name_or_path), device=self.device)
        try:
            import faiss
            self.index = faiss.read_index(str(index_path))
            self.backend = "faiss"
        except ImportError as e:  # faiss missing, or its DLL is blocked by the OS
            emb_path = Path(index_path).with_name("emb.npy")  # saved next to games.faiss
            if not emb_path.exists():
                raise
            print(f"[sbert] faiss unavailable ({e}); using exact numpy search over {emb_path.name}")
            self.index = _NumpyFlatIP(np.load(emb_path))
            self.backend = "numpy"
        # position i in the index == row i of games_clean.parquet == doc_ids[i]
        self.doc_ids = [str(x) for x in np.load(ids_path)]
        assert self.index.ntotal == len(self.doc_ids), "index and app_ids.npy do not match"
        dim = (self.model.get_embedding_dimension() if hasattr(self.model, "get_embedding_dimension")
            else self.model.get_sentence_embedding_dimension())  # method was renamed in newer versions
        assert self.index.d == dim, "index dimension does not match the model (wrong model / wrong index folder?)"
        self._lock = threading.Lock()  # Flask serves requests in threads; keep encode + search one at a time
        self._encode("warm up")  # first call is slow; pay it at startup, not on the first request

    def _encode(self, text):
        return self.model.encode([text], normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")

    def __call__(self, query, top_k):
        with self._lock:
            scores, idx = self.index.search(self._encode(query), min(top_k, self.index.ntotal))
        return [(self.doc_ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i != -1]


def build_index(parquet_path, model_name_or_path, out_dir, batch_size=128, device=None):
    """Encode doc_text of every row (in file order); save games.faiss, app_ids.npy, emb.npy, index_info.json."""
    import faiss
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(parquet_path, columns=["app_id", "doc_text"])  # no sorting / filtering
    assert df["app_id"].is_unique, "app_id is not unique"
    assert df["doc_text"].notna().all() and (df["doc_text"].str.len() > 0).all(), "empty doc_text found"
    model = SentenceTransformer(str(model_name_or_path), device=device)

    t0 = time.time()
    emb = model.encode(df["doc_text"].tolist(), batch_size=batch_size, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True).astype("float32")
    print(f"encoded {emb.shape} in {time.time() - t0:.0f}s")

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "games.faiss"))
    np.save(out / "app_ids.npy", df["app_id"].to_numpy())
    np.save(out / "emb.npy", emb)
    with open(out / "index_info.json", "w") as f:
        json.dump({"model": str(model_name_or_path), "n": int(index.ntotal), "dim": int(index.d),
                   "source": Path(parquet_path).name, "text_column": "doc_text", "normalized": True,
                   "metric": "inner product (= cosine)",
                   "built_at": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_index(args.parquet, args.model, args.out)
