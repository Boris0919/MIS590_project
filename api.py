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
# Retrievers  (real ones, each with a mock fallback)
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
# STEAM_SBERT_DIR is accepted as an alias of SBERT_INDEX.
# A mismatch between the index and app_ids.npy raises AssertionError on purpose (not caught below):
# that is a broken setup, not something to hide behind mock results.
INDEX_DIR = Path(os.environ.get("SBERT_INDEX") or os.environ.get("STEAM_SBERT_DIR")
                 or Path(__file__).resolve().parent / "data" / "index" / "sbert")
try:
    from sbert.sbert_retriever import SbertRetriever
    SBERT = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",
                           INDEX_DIR / "games.faiss", INDEX_DIR / "app_ids.npy")
    print(f"[sbert] index ready: {SBERT.index.ntotal:,} docs from {INDEX_DIR}")
except (FileNotFoundError, RuntimeError, ImportError, OSError) as e:
    print(f"[sbert] real retriever unavailable ({e!r}); using mock")
    SBERT = None
    if os.name == "nt" and not str(INDEX_DIR).isascii():
        print("[sbert] hint: on Windows, faiss cannot open files under a path with non-ASCII "
              "characters (e.g. Chinese folder names). Copy games.faiss and app_ids.npy to an "
              "ASCII-only folder such as C:\\gameseek_index\\sbert and set SBERT_INDEX to it.")

# Sanity checks. BM25 and SBERT can only be compared side by side if they search the same games
# (True / False = same / different corpus; None = at least one of them is the mock).
if BM25_RETRIEVER is not None and SBERT is not None:
    SAME_CORPUS = BM25_RETRIEVER.app_ids == SBERT.doc_ids
    if not SAME_CORPUS:
        print(f"[warn] BM25 indexes {len(BM25_RETRIEVER.app_ids):,} games but SBERT indexes "
              f"{len(SBERT.doc_ids):,}: they search DIFFERENT corpora, so side-by-side "
              f"results are not comparable. Use the same parquet / index pair for both.")
else:
    SAME_CORPUS = None

# The SBERT index and the loaded data must come from the same parquet. Ids that are missing from
# the data are skipped by the API (e.g. STEAM_DATA=sample but the full SBERT index), so searches
# would return fewer results than asked for.
if SBERT is not None and GAMES_DF is None:
    print("[warn] SBERT is loaded but the metadata parquet is missing, so every result "
          "would be dropped (no names to show). Put data/games_clean.parquet in place "
          "or set STEAM_DATA.")
elif SBERT is not None:
    _in_data = pd.Index([int(g) for g in SBERT.doc_ids]).isin(GAMES_DF.index)
    if not _in_data.all():
        print(f"[sbert] WARNING: only {_in_data.mean():.1%} of the indexed games exist in "
              f"{DATA_PATH.name} ({(~_in_data).sum():,} missing, their results are skipped); "
              "set STEAM_DATA and SBERT_INDEX as a matching pair (both sample, or both full)")


# [C/D] Fine-tuned SBERT = D's model folder + the index C built WITH THAT MODEL (query and document
# vectors must come from the same model, so never pair it with the un-fine-tuned index).
#   model folder: models/minilm-steam-v1/   (D's folder as delivered; override: SBERT_FT_MODEL)
#   index folder: data/index/sbert_ft/   (override: SBERT_FT_INDEX)
# Until both are installed, "sbert_ft" stays an alias of the un-fine-tuned sbert. Neither folder is in git.
FT_MODEL_DIR = Path(os.environ.get("SBERT_FT_MODEL")
                    or Path(__file__).resolve().parent / "models" / "minilm-steam-v1")
FT_INDEX_DIR = Path(os.environ.get("SBERT_FT_INDEX")
                    or Path(__file__).resolve().parent / "data" / "index" / "sbert_ft")
SBERT_FT = None
_ft_missing = [name for name, ok in (
    (f"model folder {FT_MODEL_DIR} (needs modules.json)", (FT_MODEL_DIR / "modules.json").exists()),
    (f"index {FT_INDEX_DIR} (needs games.faiss + app_ids.npy)",
     (FT_INDEX_DIR / "games.faiss").exists() and (FT_INDEX_DIR / "app_ids.npy").exists())) if not ok]
if _ft_missing:
    print(f"[sbert_ft] not installed, missing: {'; '.join(_ft_missing)} -> 'sbert_ft' is an alias of sbert")
else:
    try:
        from sbert.sbert_retriever import SbertRetriever
        SBERT_FT = SbertRetriever(FT_MODEL_DIR, FT_INDEX_DIR / "games.faiss", FT_INDEX_DIR / "app_ids.npy")
        print(f"[sbert_ft] index ready: {SBERT_FT.index.ntotal:,} docs from {FT_INDEX_DIR}")
        if SBERT is not None and SBERT_FT.doc_ids != SBERT.doc_ids:
            print("[warn] the fine-tuned index and the base SBERT index cover different games "
                  "(different parquet?): sbert vs sbert_ft results are not comparable.")
    except (FileNotFoundError, RuntimeError, ImportError, OSError) as e:
        print(f"[sbert_ft] real retriever unavailable ({e!r}); 'sbert_ft' is an alias of sbert")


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


def retrieve_sbert_ft(query: str, top_k: int):
    """Fine-tuned SBERT (D's model + its own index). Same interface as retrieve_sbert.

    Falls back to the un-fine-tuned sbert (an alias) while the model / index are not installed.
    """
    if SBERT_FT is None:
        return retrieve_sbert(query, top_k)
    return SBERT_FT(query, top_k)


# ---------------------------------------------------------------------------
# [C] Metadata filters (price / free / multiplayer), applied to EVERY model the same way
# ---------------------------------------------------------------------------
# Lookup tables are built ONCE at startup from A's data (O(1) per hit). A filter is applied
# AFTER retrieval: ask the retriever for more candidates than top_k, drop the games that fail
# the filter, keep the first top_k survivors. The index itself is never filtered or re-ordered.
if GAMES_DF is not None:
    _PRICE = GAMES_DF["price"].astype(float).to_dict()
    _MULTI = GAMES_DF["is_multiplayer"].fillna(False).astype(bool).to_dict()
else:
    _PRICE, _MULTI = {}, {}


def _passes(gid, max_price, multiplayer_only, free_only=False) -> bool:
    """True if the game satisfies the filters. Games with unknown metadata fail an active filter."""
    try:
        key = int(gid)
    except ValueError:
        return False
    p = _PRICE.get(key)
    unknown_price = p is None or p != p  # p != p: price is NaN
    if max_price is not None and (unknown_price or p > max_price):
        return False
    if free_only and (unknown_price or p != 0):  # same definition as A's is_free: price == 0
        return False
    if multiplayer_only and not _MULTI.get(key, False):
        return False
    return True


def _search_with_filters(retriever, query, top_k, max_price=None, multiplayer_only=False,
                         free_only=False):
    """retriever(query, k) -> [(game_id, score)], best first.

    Exact: the result is the first top_k games of the retriever's full ranking that pass the
    filters. With no filter it is a plain retriever call (same behaviour as before).
    """
    if max_price is None and not multiplayer_only and not free_only:
        return retriever(query, top_k)
    cap = max(len(GAMES_DF), top_k) if GAMES_DF is not None else top_k
    fetch = min(max(top_k * 10, 100), cap)
    while True:
        hits = retriever(query, fetch)
        kept = [(g, s) for g, s in hits if _passes(g, max_price, multiplayer_only, free_only)]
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


def parse_filters(body):
    """Read the optional filters from the request body -> ((max_price, multiplayer_only,
    free_only), error message or None).

    Two equivalent request shapes are accepted, so every front end keeps working:
      flat:    {"max_price": 15, "multiplayer_only": true, "free_only": true}
      nested:  {"filters": {"max_price": 15, "multiplayer": true, "free_only": true}}
    A key set in the nested object overrides the flat one; null means "not set".
    max_price: number >= 0 (USD, free games cost 0); the booleans must be true / false.
    """
    raw = {"max_price": body.get("max_price"),
           "multiplayer_only": body.get("multiplayer_only"),
           "free_only": body.get("free_only")}
    nested = body.get("filters")
    if nested is not None:
        allowed = {"max_price", "multiplayer_only", "multiplayer", "free_only"}
        if not isinstance(nested, dict):
            return (None, False, False), "'filters' must be an object."
        if set(nested) - allowed:
            return (None, False, False), \
                f"Unknown filter(s) {sorted(set(nested) - allowed)}; allowed: {sorted(allowed)}."
        for key, val in nested.items():
            if val is not None:
                raw["multiplayer_only" if key == "multiplayer" else key] = val

    price = raw["max_price"]
    if price is not None and (isinstance(price, bool) or not isinstance(price, (int, float))
                              or not math.isfinite(price) or price < 0):
        return (None, False, False), "'max_price' must be a non-negative number (USD) or null."
    for key in ("multiplayer_only", "free_only"):
        if raw[key] is not None and not isinstance(raw[key], bool):
            return (None, False, False), f"'{key}' must be true or false."
    return (price, raw["multiplayer_only"] is True, raw["free_only"] is True), None


# Model name (the "model" field in the request) -> retriever function.
# "sbert_ft": see retrieve_sbert_ft (real once D's model and its index are installed).
RETRIEVERS = {
    "bm25": retrieve_bm25,
    "sbert": retrieve_sbert,
    "sbert_ft": retrieve_sbert_ft,
}
assert set(RETRIEVERS) == VALID_MODELS


# ---------------------------------------------------------------------------
# HTTP layer (should not need changes when real data arrives)
# ---------------------------------------------------------------------------
def error(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


@app.get("/health")
def health():
    return jsonify({
        "status": "ok", "mode": "mock" if GAMES_DF is None else "data",
        "games_loaded": 0 if GAMES_DF is None else len(GAMES_DF),
        "retrievers": {"bm25": "real" if BM25_RETRIEVER else "mock",
                       "sbert": "real" if SBERT is not None else "mock",
                       "sbert_ft": ("real" if SBERT_FT is not None
                     else "alias of sbert" if SBERT is not None else "mock")},
        "corpus": {"bm25_docs": BM25_RETRIEVER.index.N if BM25_RETRIEVER else None,
                   "sbert_docs": len(SBERT.doc_ids) if SBERT is not None else None,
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

    # Optional filters (see parse_filters for the accepted shapes): price <= max_price (USD, free
    # games have price 0), only games with a multiplayer mode, only free games.
    (max_price, multiplayer_only, free_only), filter_error = parse_filters(body)
    if filter_error:
        return error(filter_error)
    if (max_price is not None or multiplayer_only or free_only) and GAMES_DF is None:
        return error("Filters need A's data file (data/games_clean.parquet); "
                     "the API is running in mock mode.", 503)

    # latency_ms measures server-side work only (retrieval + filtering + metadata join).
    t0 = time.perf_counter()
    try:
        hits = _search_with_filters(RETRIEVERS[model], query.strip(), top_k,
                                    max_price, multiplayer_only, free_only)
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
        "filters": {"max_price": max_price, "multiplayer_only": multiplayer_only,
                    "free_only": free_only},
        "latency_ms": latency_ms,
        "results": results,
    })


if __name__ == "__main__":
    # use_reloader=False: the reloader would import this file twice and build the
    # 130k-doc BM25 index twice (2x startup time and memory).
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
