"""Check that bm25_retriever.py reproduces B's reported results.

Run on the 2,000-row SAMPLE (B's numbers come from it; on the full 130k data the
IDF values change, so scores and rankings legitimately differ):

    python check_bm25.py data/games_clean_sample.parquet

Expected values come from B's bm25_baseline.ipynb output / bm25_top10.csv.
"""
import sys

import pandas as pd

from bm25_retriever import BM25Retriever

path = sys.argv[1] if len(sys.argv) > 1 else "data/games_clean_sample.parquet"
df = pd.read_parquet(path, columns=["app_id", "name", "doc_text"])
assert len(df) == 2000, f"expected the 2,000-row sample, got {len(df):,} rows"
names = dict(zip(df["app_id"].astype(str), df["name"]))

r = BM25Retriever(df["app_id"].tolist(), df["doc_text"].tolist())
print(f"index: {r.index.N:,} docs, {len(r.index.postings):,} terms, "
      f"{sum(len(i) for i, _ in r.index.postings.values()):,} postings, "
      f"avgdl {r.index.avgdl:.1f}, built in {r.build_seconds:.2f}s")
assert (r.index.N, len(r.index.postings), round(r.index.avgdl, 1)) == (2000, 10255, 47.8), \
    "index size differs from B's report (2,000 docs / 10,255 terms / avgdl 47.8)"

# 1) Q1 from bm25_top10.csv: exact app_ids and scores (4 decimals)
q1 = "Relaxing open-world exploration game with beautiful art style and ambient soundtrack"
expected = [("2991110", 16.0939), ("371450", 15.3861), ("1629600", 13.5025),
            ("1042780", 13.3994), ("1419290", 13.2742)]
got = r.search(q1, 5)
for (eid, es), (gid, gs) in zip(expected, got):
    assert gid == eid and abs(gs - es) < 1e-4, f"Q1 mismatch: expected {eid} {es}, got {gid} {gs:.4f}"
print("OK  Q1 top-5 ids and scores match B's bm25_top10.csv")

# 2) names/scores printed in B's notebook for 'open world survival game'
exp = [("UnReal World", 12.81), ("Wild West Survival", 11.72), ("deer hunter II", 10.88),
       ("The Isle", 10.36), ("DelayedSun", 9.91)]
got = r.search("open world survival game", 5)
for (en, es), (gid, gs) in zip(exp, got):
    assert names[gid] == en and abs(gs - es) < 0.006, \
        f"survival mismatch: expected {en} {es}, got {names[gid]} {gs:.2f}"
print("OK  'open world survival game' top-5 names and scores match B's notebook")

# 3) edge cases the API relies on
assert r.search("the of and", 5) == [], "stop-word-only query should return []"
assert r.search("zzzzqqqq", 5) == [], "unknown term should return []"
assert all(isinstance(g, str) for g, _ in r.search("zombie", 5)), "game_id must be str"
print("OK  edge cases (stop words only, unknown term, str ids)")
print("\nAll checks passed.")
