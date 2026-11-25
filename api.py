import math
import os
import re
import time

from flask import Flask, jsonify, request

app = Flask(__name__)

VALID_MODELS = {"bm25", "sbert", "sbert_ft"}
MAX_TOP_K = 50


# ---------------------------------------------------------------------------
# [3] A: metadata source
# ---------------------------------------------------------------------------
# A's cleaned data (data/games_clean.parquet, built by preprocessing/preprocess.py),
# loaded ONCE at startup. Indexed by app_id (int); the API's game_id is str(app_id).
# If the parquet is missing, the API falls back to the mock list below.
from pathlib import Path

import numpy as np
import pandas as pd

# STEAM_DATA overrides the file, e.g. STEAM_DATA=data/games_clean_sample.parquet python api.py
# (the 2,000-row sample is what B's reported numbers and C's FAISS index were built on).
DATA_PATH = Path(os.environ.get(
    "STEAM_DATA", Path(__file__).resolve().parent / "data" / "games_clean.parquet"))
try:
    GAMES_DF = pd.read_parquet(
        DATA_PATH,
        columns=["app_id", "name", "short_description", "header_image",
                 "price", "is_free", "is_multiplayer"],
    ).set_index("app_id")
except (FileNotFoundError, OSError):
    GAMES_DF = None

# Column arrays for the metadata filters (same row order as GAMES_DF), so a filter
# over a few thousand candidates is one vectorised lookup instead of a loop of .loc.
if GAMES_DF is not None:
    _PRICE = GAMES_DF["price"].to_numpy(dtype=float)
    _IS_FREE = GAMES_DF["is_free"].to_numpy(dtype=bool)
    _IS_MULTI = GAMES_DF["is_multiplayer"].to_numpy(dtype=bool)

# ---------------------------------------------------------------------------
# [1] B: BM25 retriever  (B's bm25_baseline.ipynb, packaged in bm25_retriever.py)
# ---------------------------------------------------------------------------
# Built ONCE at startup from the same parquet (reads app_id + doc_text, in file
# order). The index is read-only afterwards, so concurrent requests are safe.
# If the parquet is missing, retrieve_bm25() falls back to the mock below.
from bm25_retriever import BM25Retriever

try:
    BM25_RETRIEVER = BM25Retriever.from_parquet(DATA_PATH)
    print(f"[bm25] index ready: {BM25_RETRIEVER.index.N:,} docs "
          f"in {BM25_RETRIEVER.build_seconds:.1f}s")
except (FileNotFoundError, OSError) as e:
    BM25_RETRIEVER = None
    print(f"[bm25] real index unavailable ({e!r}); serving MOCK bm25 results")

# ---------------------------------------------------------------------------
# [2] C: SBERT + FAISS retriever  (sbert/sbert_retriever.py; see sbert/README.md)
# ---------------------------------------------------------------------------
# Loaded ONCE at startup: the MiniLM model (downloaded from Hugging Face on the
# first run, so that run needs internet) + games.faiss + app_ids.npy from
# data/index/sbert/ (override the folder with STEAM_SBERT_DIR).
# If the index files are missing or faiss / torch / sentence-transformers is not
# installed, retrieve_sbert() falls back to the mock below. A mismatch between the
# index and app_ids.npy raises AssertionError on purpose: that is a broken setup,
# not something to hide behind mock results.
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_DIR = Path(os.environ.get(
    "STEAM_SBERT_DIR", Path(__file__).resolve().parent / "data" / "index" / "sbert"))
try:
    from sbert.sbert_retriever import SbertRetriever

    SBERT = SbertRetriever(SBERT_MODEL, SBERT_DIR / "games.faiss", SBERT_DIR / "app_ids.npy")
    print(f"[sbert] index ready: {SBERT.index.ntotal:,} docs from {SBERT_DIR}")
except (FileNotFoundError, RuntimeError, ImportError, OSError) as e:
    SBERT = None
    print(f"[sbert] real retriever unavailable ({e!r}); serving MOCK sbert results")

# BM25 and SBERT can only be compared side by side if they search the same games.
# True/False = same / different corpus; None = at least one of them is the mock.
if BM25_RETRIEVER is not None and SBERT is not None:
    SAME_CORPUS = BM25_RETRIEVER.app_ids == SBERT.doc_ids
    if not SAME_CORPUS:
        print(f"[warn] BM25 indexes {len(BM25_RETRIEVER.app_ids):,} games but SBERT indexes "
              f"{len(SBERT.doc_ids):,}: they search DIFFERENT corpora, so side-by-side "
              f"results are not comparable. Use the same parquet / index pair for both.")
else:
    SAME_CORPUS = None
if SBERT is not None and GAMES_DF is None:
    print("[warn] SBERT is loaded but the metadata parquet is missing, so every result "
          "would be dropped (no names to show). Put data/games_clean.parquet in place "
          "or set STEAM_DATA.")
elif SBERT is not None:
    _missing = sum(1 for g in SBERT.doc_ids if int(g) not in GAMES_DF.index)
    if _missing:
        print(f"[warn] {_missing:,} of SBERT's {len(SBERT.doc_ids):,} ids are not in the "
              f"metadata parquet ({DATA_PATH.name}); those results will be skipped.")

# MOCK: fallback only, used when a real retriever / data file is unavailable.
# Note: mock id "1002" collides with a real game (Rag Doll Kung Fu); when the
# parquet is loaded, real data wins, so that one mock result shows the real game.
MOCK_GAMES = [
    {"game_id": "1001", "name": "Quiet Meadows", "description": "Relaxing open-world exploration game with a gentle ambient soundtrack and beautiful art style.", "header_image": None},
    {"game_id": "1002", "name": "Wanderlight", "description": "Explore a vast open world at your own pace. Relaxing, colorful, no combat.", "header_image": None},
    {"game_id": "1003", "name": "Ashfall Colony", "description": "Post-apocalyptic survival game featuring base building and deep resource management.", "header_image": None},
    {"game_id": "1004", "name": "Oath of Embers", "description": "Story-rich RPG with meaningful moral choices and multiple branching endings.", "header_image": None},
    {"game_id": "1005", "name": "Spire Protocol", "description": "Fast-paced sci-fi roguelike deckbuilding game with permadeath.", "header_image": None},
    {"game_id": "1006", "name": "Driftwood Isles", "description": "A cozy exploration game across tropical islands. Relaxing sailing and fishing.", "header_image": None},
    {"game_id": "1007", "name": "Iron Hollow", "description": "Survival crafting in a frozen wasteland. Build a base and manage scarce resources.", "header_image": None},
    {"game_id": "1008", "name": "Crossroads of Fate", "description": "Narrative RPG where every choice matters and the story branches into many endings.", "header_image": None},
    {"game_id": "1009", "name": "Neon Deck", "description": "Cyberpunk roguelike deckbuilder. Fast runs, permadeath, hundreds of cards.", "header_image": None},
    {"game_id": "1010", "name": "Skyward Trails", "description": "Open-world adventure with relaxing exploration, stunning scenery and calm music.", "header_image": None},
    {"game_id": "1011", "name": "Party Blocks", "description": "Family-friendly multiplayer party game for kids and parents.", "header_image": None},
    {"game_id": "1012", "name": "Lantern Keeper", "description": "A short, relaxing puzzle adventure about tending a lighthouse.", "header_image": None},
]
_MOCK_BY_ID = {g["game_id"]: g for g in MOCK_GAMES}


def get_game_metadata(game_id: str):
    """Return {name, description, header_image} for a game_id, or None.

    Looks up A's cleaned data first; falls back to the mock list.
    Keep the returned keys the same: the response shape is a contract.
    """
    if GAMES_DF is not None:
        try:
            row = GAMES_DF.loc[int(game_id)]
        except (KeyError, ValueError):
            row = None
        if row is not None:
            return {"name": row["name"],
                    "description": row["short_description"],
                    "header_image": row["header_image"] or None}
    return _MOCK_BY_ID.get(game_id)


def steam_url(game_id: str) -> str:
    return f"https://store.steampowered.com/app/{game_id}/"


# ---------------------------------------------------------------------------
# Retrievers  (mock implementations; real ones plug in here)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve_bm25(query: str, top_k: int):
    """B's real BM25 (inverted index, k1=1.5, b=0.75, Lucene IDF).

    Returns [(game_id: str, score: float)], best first. Scores are unbounded
    BM25 sums, NOT comparable with SBERT cosine similarity.
    Falls back to the mock when the parquet was not found at startup.
    """
    if BM25_RETRIEVER is not None:
        return BM25_RETRIEVER.search(query, top_k)
    return _mock_bm25(query, top_k)


def _mock_bm25(query: str, top_k: int):
    """MOCK: plain keyword overlap, used only when no data file is available."""
    q = set(_tokenize(query))
    scored = []
    for g in MOCK_GAMES:
        overlap = len(q & set(_tokenize(g["name"] + " " + g["description"])))
        if overlap > 0:
            scored.append((g["game_id"], float(overlap)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# MOCK only: tiny synonym table so the fake "semantic" results differ from
# BM25 and the side-by-side comparison in the UI looks meaningful.
_MOCK_SYNONYMS = {
    "relaxing": {"cozy", "calm", "gentle"},
    "cozy": {"relaxing", "calm"},
    "exploration": {"explore", "adventure"},
    "survival": {"crafting", "wasteland"},
    "story": {"narrative"},
    "roguelike": {"deckbuilder", "deckbuilding"},
    "kids": {"family"},
}


def retrieve_sbert(query: str, top_k: int):
    """C's real SBERT: all-MiniLM-L6-v2 query encoding + FAISS IndexFlatIP search.

    Returns [(game_id: str, score: float)], best first. Scores are cosine
    similarities (roughly 0-1), NOT comparable with BM25 scores; the UI
    compares by rank. Falls back to the mock when the index was not loaded.
    """
    if SBERT is not None:
        return SBERT(query, top_k)
    return _mock_sbert(query, top_k)


def _mock_sbert(query: str, top_k: int):
    """MOCK: keyword overlap with synonym expansion, scaled to 0-1. Fallback only."""
    q = set(_tokenize(query))
    expanded = set(q)
    for t in q:
        expanded |= _MOCK_SYNONYMS.get(t, set())
    scored = []
    for g in MOCK_GAMES:
        doc = set(_tokenize(g["name"] + " " + g["description"]))
        hit = len(q & doc) + 0.5 * len((expanded - q) & doc)
        if hit > 0:
            scored.append((g["game_id"], round(min(hit / max(len(q), 1), 1.0), 3)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# Model name (the "model" field in the request) -> retriever function.
# TODO(D): "sbert_ft" is an ALIAS of the un-fine-tuned sbert until D delivers.
# When D's model is ready, build its own index
#     python sbert/sbert_retriever.py --parquet data/games_clean.parquet \
#         --model <D's model path> --out data/index/sbert_ft
# load it exactly like SBERT above (SbertRetriever(<D's model path>,
# data/index/sbert_ft/games.faiss, data/index/sbert_ft/app_ids.npy)) and point
# this entry at a function that calls it. Never reuse the un-fine-tuned index.
RETRIEVERS = {
    "bm25": retrieve_bm25,
    "sbert": retrieve_sbert,
    "sbert_ft": retrieve_sbert,
}
assert set(RETRIEVERS) == VALID_MODELS


# ---------------------------------------------------------------------------
# HTTP layer (should not need changes when real data arrives)
# ---------------------------------------------------------------------------
def error(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# --- metadata filters --------------------------------------------------------
# Optional request field:  "filters": {"max_price": 15, "free_only": true, "multiplayer": true}
# Applied AFTER retrieval (the indexes are never filtered), identically for every model.
# When a filter is on we over-fetch (top_k * OVERFETCH, widening up to MAX_FETCH) so that
# top_k results can survive; a very strict filter may still return fewer than top_k.
OVERFETCH = 10
MAX_FETCH = 2000
FILTER_KEYS = {"max_price", "free_only", "multiplayer"}


def parse_filters(raw):
    """Validate the optional 'filters' object -> (filters or None, error message or None).

    Only switched-on filters are kept (free_only / multiplayer: false means "no filter")."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, "'filters' must be an object."
    unknown = set(raw) - FILTER_KEYS
    if unknown:
        return None, f"Unknown filter(s) {sorted(unknown)}; allowed: {sorted(FILTER_KEYS)}."
    out = {}
    price = raw.get("max_price")
    if price is not None:
        if isinstance(price, bool) or not isinstance(price, (int, float)) \
                or not math.isfinite(price) or price < 0:
            return None, "'filters.max_price' must be a number >= 0."
        out["max_price"] = float(price)
    for key in ("free_only", "multiplayer"):
        val = raw.get(key)
        if val is not None:
            if not isinstance(val, bool):
                return None, f"'filters.{key}' must be true or false."
            if val:
                out[key] = True
    return (out or None), None


def apply_filters(hits, flt):
    """Keep the hits whose game passes `flt`, in the same order. Ids that are not in
    A's data cannot be checked, so they are dropped when a filter is on."""
    if not flt or not hits:
        return hits
    ids = []
    for gid, _ in hits:
        try:
            ids.append(int(gid))
        except ValueError:
            ids.append(-1)
    pos = GAMES_DF.index.get_indexer(ids)
    keep = pos >= 0
    pos = np.where(keep, pos, 0)
    if "max_price" in flt:
        keep &= _PRICE[pos] <= flt["max_price"]
    if flt.get("free_only"):
        keep &= _IS_FREE[pos]
    if flt.get("multiplayer"):
        keep &= _IS_MULTI[pos]
    return [h for h, k in zip(hits, keep) if k]


def run_retriever(model: str, query: str, top_k: int, flt):
    """Call the model's retriever, then post-filter on metadata; returns <= top_k hits."""
    fetch_k = top_k if not flt else min(top_k * OVERFETCH, MAX_FETCH)
    while True:
        hits = RETRIEVERS[model](query, fetch_k)
        kept = apply_filters(hits, flt)
        exhausted = len(hits) < fetch_k          # the retriever has nothing more to give
        if not flt or len(kept) >= top_k or exhausted or fetch_k >= MAX_FETCH:
            return kept[:top_k]
        fetch_k = min(fetch_k * 4, MAX_FETCH)


@app.get("/health")
def health():
    return jsonify({
        "status": "ok", "mode": "mock" if GAMES_DF is None else "data",
        "games_loaded": 0 if GAMES_DF is None else len(GAMES_DF),
        "retrievers": {"bm25": "real" if BM25_RETRIEVER else "mock",
                       "sbert": "real" if SBERT else "mock",
                       "sbert_ft": "alias of sbert" if SBERT else "mock"},
        "corpus": {"bm25_docs": BM25_RETRIEVER.index.N if BM25_RETRIEVER else None,
                   "sbert_docs": len(SBERT.doc_ids) if SBERT else None,
                   "same": SAME_CORPUS},
        "filters_available": GAMES_DF is not None,
    })


@app.post("/search")
def search():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error("Request body must be JSON.")

    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return error("'query' must be a non-empty string.")

    model = body.get("model", "bm25")
    if model not in VALID_MODELS:
        return error(f"'model' must be one of {sorted(VALID_MODELS)}.")

    top_k = body.get("top_k", 10)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        return error(f"'top_k' must be an integer between 1 and {MAX_TOP_K}.")

    flt, flt_error = parse_filters(body.get("filters"))
    if flt_error:
        return error(flt_error)
    if flt and GAMES_DF is None:
        return error("Filters need A's data file (data/games_clean.parquet); "
                     "the API is running in mock mode.", 503)

    # latency_ms measures server-side work only (retrieval + filtering + metadata join).
    t0 = time.perf_counter()
    try:
        hits = run_retriever(model, query.strip(), top_k, flt)
    except Exception as e:  # a teammate's retriever crashed; tell the UI why
        return error(f"Retriever '{model}' failed: {e}", 503)

    results = []
    for rank, (gid, score) in enumerate(hits, start=1):
        meta = get_game_metadata(str(gid))
        if meta is None:  # id returned by the retriever but missing in A's data
            continue
        results.append({
            "game_id": str(gid),
            "name": meta["name"],
            "description": meta["description"],
            "score": round(float(score), 4),
            "rank": len(results) + 1,
            "header_image": meta.get("header_image"),
            "steam_url": steam_url(str(gid)),
        })

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return jsonify({
        "query": query,
        "model": model,
        "filters": flt,
        "total": len(results),
        "latency_ms": latency_ms,
        "results": results,
    })


if __name__ == "__main__":
    # use_reloader=False: the reloader would import this file twice and build the
    # 130k-doc BM25 index twice (2x startup time and memory).
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)