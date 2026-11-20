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

# MOCK: still used by the mock retrievers below. Delete once B / C / D plug in real ones.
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


# [C] Real SBERT retriever: model + FAISS index are loaded ONCE at startup.
# The index files are NOT in git (see sbert/README.md); if they are missing, fall back to the mock.
# SBERT_INDEX overrides the folder, e.g. SBERT_INDEX=data/index/sbert_sample (needed when STEAM_DATA is the sample).
INDEX_DIR = Path(os.environ.get(
    "SBERT_INDEX", Path(__file__).resolve().parent / "data" / "index" / "sbert"))
try:
    from sbert.sbert_retriever import SbertRetriever
    SBERT = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",
                           INDEX_DIR / "games.faiss", INDEX_DIR / "app_ids.npy")
except (FileNotFoundError, RuntimeError, ImportError, OSError) as e:
    print(f"[sbert] real retriever unavailable ({e}); using mock")
    SBERT = None

# Sanity check: the SBERT index and the loaded data must come from the same parquet. If most indexed
# games are missing from the data (e.g. STEAM_DATA=sample but the full SBERT index), api.py skips them
# and searches return almost nothing.
if SBERT is not None and GAMES_DF is not None:
    _in_data = pd.Index([int(g) for g in SBERT.doc_ids]).isin(GAMES_DF.index).mean()
    if _in_data < 0.99:
        print(f"[sbert] WARNING: only {_in_data:.1%} of the indexed games exist in {DATA_PATH.name}; "
              "set STEAM_DATA and SBERT_INDEX as a matching pair (both sample, or both full)")


def _retrieve_sbert_mock(query: str, top_k: int):
    """MOCK fallback: keyword overlap with synonym expansion, scaled to 0-1."""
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


def retrieve_sbert(query: str, top_k: int):
    """SBERT (all-MiniLM-L6-v2, not fine-tuned) encode + FAISS IndexFlatIP search.

    Returns [(game_id: str, score: float)], best first. Scores are cosine similarities
    (roughly 0-1), NOT comparable with BM25 scores. The UI compares by rank, not by raw score.
    Falls back to the mock when the index files are missing.
    """
    if SBERT is None:
        return _retrieve_sbert_mock(query, top_k)
    return SBERT(query, top_k)


# ---------------------------------------------------------------------------
# [C] Metadata filters (price / multiplayer), applied to EVERY model the same way
# ---------------------------------------------------------------------------
# Lookup tables are built ONCE at startup from A's data (O(1) per hit). A filter is applied
# AFTER retrieval: ask the retriever for more candidates than top_k, drop the games that fail
# the filter, keep the first top_k survivors. The index itself is never filtered or re-ordered.
if GAMES_DF is not None:
    _PRICE = GAMES_DF["price"].astype(float).to_dict()
    _MULTI = GAMES_DF["is_multiplayer"].fillna(False).astype(bool).to_dict()
else:
    _PRICE, _MULTI = {}, {}


def _passes(gid, max_price, multiplayer_only) -> bool:
    """True if the game satisfies the filters. Games with unknown metadata fail an active filter."""
    try:
        key = int(gid)
    except ValueError:
        return False
    if max_price is not None:
        p = _PRICE.get(key)
        if p is None or p != p or p > max_price:  # p != p: price is NaN
            return False
    if multiplayer_only and not _MULTI.get(key, False):
        return False
    return True


def _search_with_filters(retriever, query, top_k, max_price=None, multiplayer_only=False):
    """retriever(query, k) -> [(game_id, score)], best first.

    Exact: the result is the first top_k games of the retriever's full ranking that pass the
    filters. With no filter it is a plain retriever call (same behaviour as before).
    """
    if max_price is None and not multiplayer_only:
        return retriever(query, top_k)
    cap = max(len(GAMES_DF), top_k) if GAMES_DF is not None else top_k
    fetch = min(max(top_k * 10, 100), cap)
    while True:
        hits = retriever(query, fetch)
        kept = [(g, s) for g, s in hits if _passes(g, max_price, multiplayer_only)]
        # stop when: enough survivors / the retriever has nothing more to give / we asked for everything
        if len(kept) >= top_k or len(hits) < fetch or fetch >= cap:
            return kept[:top_k]
        fetch = min(fetch * 5, cap)


def _extra_fields(gid) -> dict:
    """Extra result fields for the UI (None when unknown, e.g. mock games)."""
    try:
        key = int(gid)
    except ValueError:
        return {"price": None, "is_multiplayer": None}
    p, m = _PRICE.get(key), _MULTI.get(key)
    return {"price": None if p is None or p != p else round(p, 2),
            "is_multiplayer": None if m is None else bool(m)}


# Model name (the "model" field in the request) -> retriever function.
# TODO(D): when the fine-tuned model is ready, point "sbert_ft" at D's
# retriever (same interface as retrieve_sbert).
RETRIEVERS = {
    "bm25": retrieve_bm25,
    "sbert": retrieve_sbert,
    "sbert_ft": retrieve_sbert,  # MOCK: reuses sbert until D delivers
}
assert set(RETRIEVERS) == VALID_MODELS


# ---------------------------------------------------------------------------
# HTTP layer (should not need changes when real data arrives)
# ---------------------------------------------------------------------------
def error(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


@app.get("/health")
def health():
    return jsonify({"status": "ok", "mode": "mock" if GAMES_DF is None else "data",
                    "games_loaded": 0 if GAMES_DF is None else len(GAMES_DF),
                    "retrievers": {"bm25": "real" if BM25_RETRIEVER else "mock",
                                   "sbert": "real" if SBERT is not None else "mock",
                                   "sbert_ft": "mock"}})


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

    # Optional filters (both may be omitted or null): keep games with price <= max_price (USD,
    # free games have price 0) and/or only games that have a multiplayer mode.
    max_price = body.get("max_price")
    if max_price is not None and (isinstance(max_price, bool) or not isinstance(max_price, (int, float))
                                  or max_price != max_price or max_price < 0):
        return error("'max_price' must be a non-negative number (USD) or null.")
    multiplayer_only = body.get("multiplayer_only", False)
    if not isinstance(multiplayer_only, bool):
        return error("'multiplayer_only' must be true or false.")

    # latency_ms measures server-side work only (retrieval + metadata join).
    t0 = time.perf_counter()
    try:
        hits = _search_with_filters(RETRIEVERS[model], query.strip(), top_k, max_price, multiplayer_only)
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
            **_extra_fields(gid),
        })

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return jsonify({
        "query": query,
        "model": model,
        "total": len(results),
        "filters": {"max_price": max_price, "multiplayer_only": multiplayer_only},
        "latency_ms": latency_ms,
        "results": results,
    })


if __name__ == "__main__":
    # use_reloader=False: the reloader would import this file twice and build the
    # 130k-doc BM25 index twice (2x startup time and memory).
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
