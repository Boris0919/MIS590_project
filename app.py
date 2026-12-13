import html
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st

DEFAULT_API = "http://127.0.0.1:5001"  # change if the real API lives elsewhere
MODELS = ["bm25", "sbert", "sbert_ft"]
MODEL_LABEL = {
    "bm25": "BM25 (baseline)",
    "sbert": "SBERT",
    "sbert_ft": "SBERT fine-tuned",
}
EXAMPLES = [
    "Relaxing open-world exploration game with beautiful art style and ambient soundtrack",
    "Post-apocalyptic survival game featuring base building and deep resource management",
    "Story-rich RPG with meaningful moral choices and multiple branching endings",
    "Fast-paced sci-fi roguelike deckbuilding game with permadeath",
]


# API call (runs in a worker thread: must NOT call any st.* function)
def call_search(api_url: str, query: str, model: str, top_k: int, filters=None) -> dict:
    """POST /search for one model. Never raises; returns a status dict so one
    failing model does not break the other column.
    `filters` (optional): {"max_price": 15.0, "free_only": True, "multiplayer": True}"""
    payload = {"query": query, "model": model, "top_k": top_k}
    if filters:
        payload["filters"] = filters
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{api_url}/search", json=payload, timeout=30)
        rtt_ms = round((time.perf_counter() - t0) * 1000, 1)
        if resp.status_code != 200:
            try:
                msg = resp.json().get("error", resp.text)
            except ValueError:
                msg = resp.text
            return {"ok": False, "model": model, "rtt_ms": rtt_ms,
                    "error": f"API error {resp.status_code}: {msg}"}
        return {"ok": True, "model": model, "rtt_ms": rtt_ms, "data": resp.json()}
    except requests.RequestException as e:
        rtt_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"ok": False, "model": model, "rtt_ms": rtt_ms,
                "error": f"Cannot reach the API at {api_url}. Is it running? ({e})"}


# 渲染 function
STEAM_HEADER_URL = "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{}/header.jpg"
DESC_MAX_CHARS = 320

CARD_CSS = """
<style>
.gs-cover {position: relative; width: 100%; aspect-ratio: 460 / 215; border-radius: 8px;
  overflow: hidden; background: linear-gradient(135deg, #1b2838, #2a475e);}
.gs-cover span {position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; padding: 8px; text-align: center; color: #c7d5e0;
  font-size: 0.85rem; font-weight: 600;}
.gs-cover img {position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;}
.gs-title {font-size: 1.05rem; font-weight: 700; margin: 0 0 4px 0; line-height: 1.3;}
.gs-rank {color: #66c0f4; margin-right: 6px;}
.gs-badges {margin: 0 0 6px 0;}
.gs-badge {display: inline-block; font-size: 0.72rem; padding: 1px 8px; margin: 0 4px 4px 0;
  border-radius: 999px; background: rgba(102, 192, 244, 0.18); color: inherit;
  border: 1px solid rgba(102, 192, 244, 0.55);}
.gs-badge.both {background: rgba(255, 196, 0, 0.18); border-color: rgba(255, 196, 0, 0.6);}
.gs-desc {font-size: 0.9rem; line-height: 1.45; margin: 0 0 8px 0;}
</style>
"""


def cover_url(g: dict):
    """Cover image: the API's header_image, else Steam's standard header for the app id."""
    if g.get("header_image"):
        return g["header_image"]
    gid = str(g.get("game_id", ""))
    return STEAM_HEADER_URL.format(gid) if gid.isdigit() else None


def format_price(price):
    if price is None:
        return None
    return "Free" if price == 0 else f"${price:,.2f}"


def short_text(text: str, limit: int = DESC_MAX_CHARS) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def render_game_card(g: dict, also_in: tuple = (), stacked: bool = False, wide: bool = False) -> None:
    """[2] The only place that reads result fields. Edit here if the API's
    result fields change.
    also_in: labels of the OTHER displayed models that also returned this game.
    stacked: cover above the text (used when 3 columns make side-by-side too narrow).
    wide: full-width page (1 model): give the cover a smaller share so it is not huge."""
    name = html.escape(g.get("name") or "Unknown")
    url = cover_url(g)
    # The name sits behind the image: it shows when there is no cover or the image fails to load
    # (a broken <img> with alt="" draws nothing).
    img_tag = f'<img src="{html.escape(url)}" alt="" loading="lazy">' if url else ""
    cover_html = f'<div class="gs-cover"><span>{name}</span>{img_tag}</div>'

    badges = []
    price = format_price(g.get("price"))
    if price:
        badges.append(price)
    if g.get("is_multiplayer"):
        badges.append("Multiplayer")
    badges.append(f"score {g.get('score', '-')}")
    badge_html = "".join(f'<span class="gs-badge">{html.escape(str(b))}</span>' for b in badges)
    if also_in:
        badge_html += (f'<span class="gs-badge both">🔁 also in '
                       f'{html.escape(", ".join(also_in))}</span>')

    full_desc = g.get("description") or ""
    desc = html.escape(short_text(full_desc)) if full_desc else "<i>No description</i>"

    text_html = (
        f'<p class="gs-title"><span class="gs-rank">#{g.get("rank", "-")}</span>{name}</p>'
        f'<div class="gs-badges">{badge_html}</div>'
        f'<p class="gs-desc" title="{html.escape(full_desc)}">{desc}</p>'
    )

    with st.container(border=True):
        if stacked:
            img_col = text_col = st.container()
        else:
            img_col, text_col = st.columns([1, 3] if wide else [2, 3])
        with img_col:
            st.markdown(cover_html, unsafe_allow_html=True)
        with text_col:
            st.markdown(text_html, unsafe_allow_html=True)
            if g.get("steam_url"):
                st.link_button("🛒 View on Steam", g["steam_url"], use_container_width=True)
        st.caption(f"game_id: {g.get('game_id', '-')}")


def render_result_column(result: dict, others: dict, stacked: bool = False,
                         wide: bool = False) -> None:
    """others: {label of another displayed model: set of its game_ids}."""
    st.markdown(f"### {MODEL_LABEL.get(result['model'], result['model'])}")
    if not result["ok"]:
        st.error(result["error"])
        return

    data = result["data"]
    # One compact line instead of st.metric: three metric boxes get cut off ("1…")
    # once the page is split into 2-3 columns.
    st.caption(f"**{data.get('total', 0)}** results  ·  server {data.get('latency_ms', 0)} ms"
               f"  ·  round trip {result['rtt_ms']} ms")

    games = data.get("results", [])
    if not games:
        st.info("No results found. Try different wording.")
    for g in games:
        gid = g.get("game_id")
        also_in = tuple(label for label, ids in others.items() if gid in ids)
        render_game_card(g, also_in=also_in, stacked=stacked, wide=wide)

    with st.expander("Raw response"):
        st.json(data)


def result_ids(result: dict) -> set:
    if not result["ok"]:
        return set()
    return {g.get("game_id") for g in result["data"].get("results", [])}


# 頁面樣式
st.set_page_config(page_title="Steam Semantic Search", page_icon="🎮", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.title("🎮 Steam Semantic Search")
st.caption("Describe the game you want in natural language.")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", DEFAULT_API).rstrip("/")
    st.subheader("Models to show")
    DEFAULT_ON = {"bm25", "sbert"}
    selected_models = [m for m in MODELS
                       if st.checkbox(MODEL_LABEL[m], value=m in DEFAULT_ON, key=f"use_{m}")]
    if not selected_models:
        st.warning("Select at least one model.")
    top_k = st.slider("Top-K", 1, 20, 5)

    st.subheader("Filters (optional)")
    use_price = st.checkbox("Max price (USD)")
    max_price = st.number_input("Max price", min_value=0.0, value=15.0, step=1.0,
                                disabled=not use_price, label_visibility="collapsed")
    free_only = st.checkbox("Free games only")
    multiplayer = st.checkbox("Multiplayer only")
    filters = {}
    if use_price:
        filters["max_price"] = float(max_price)
    if free_only:
        filters["free_only"] = True
    if multiplayer:
        filters["multiplayer"] = True

    if st.button("Check API health"):
        try:
            r = requests.get(f"{api_url}/health", timeout=3)
            r.raise_for_status()
            st.success(f"API OK: {r.json()}")
        except requests.RequestException as e:
            st.error(f"API unreachable: {e}")

if "query_text" not in st.session_state:
    st.session_state.query_text = ""

st.write("Examples:")
ex_cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if ex_cols[i].button(ex[:38] + "…", key=f"ex{i}", use_container_width=True):
        st.session_state.query_text = ex

with st.form("search_form"):
    query = st.text_area("Query", key="query_text", height=80)
    submitted = st.form_submit_button("Search")

# The API is called ONLY when Search is pressed. The results of that search are kept in
# session_state, so ticking models, moving Top-K or changing a filter afterwards does NOT
# send any request and does not change the results on screen: the new settings are used by
# the next Search.
if submitted:
    if not query.strip():
        st.warning("Please enter a query.")
    elif not selected_models:
        st.warning("Select at least one model in the sidebar.")
    else:
        # One request per model, sent in parallel so the comparison is fair and fast.
        with st.spinner("Searching..."):
            with ThreadPoolExecutor(max_workers=len(selected_models)) as pool:
                futures = [pool.submit(call_search, api_url, query.strip(), m, top_k, filters)
                           for m in selected_models]
                st.session_state.last_search = {
                    "query": query.strip(), "models": list(selected_models),
                    "top_k": top_k, "filters": dict(filters),
                    "results": [f.result() for f in futures],
                }

last = st.session_state.get("last_search")
if last:
    results = last["results"]
    st.caption(f"Query: {last['query']}  ·  Top-K: {last['top_k']}")
    if last["filters"]:
        st.caption("Active filters: " +
                   ", ".join(f"{k}={v}" for k, v in last["filters"].items()))
    if (selected_models, top_k, filters) != (last["models"], last["top_k"], last["filters"]):
        st.caption("⚙️ Settings changed: press **Search** to apply them. "
                   "The results below are from the previous search.")

    ids = {r["model"]: result_ids(r) for r in results}
    ok = [r["model"] for r in results if r["ok"]]
    if len(ok) >= 2:
        label = lambda m: MODEL_LABEL.get(m, m)
        pairs = [f"{label(a)} ∩ {label(b)}: {len(ids[a] & ids[b])}"
                 for i, a in enumerate(ok) for b in ok[i + 1:]]
        if len(ok) == 3:
            pairs.append(f"all three: {len(set.intersection(*(ids[m] for m in ok)))}")
        st.info("Overlap (games in common) — " + "  ·  ".join(pairs) +
                "\n\nScores are not comparable across models (different scales); compare by rank.")

    # 1 model: full width. 2 models: side by side. 3 models: three columns, cards stacked
    # (cover above text) because a 1/3-width column is too narrow for image + text in a row.
    stacked = len(results) >= 3
    for col, r in zip(st.columns(len(results)), results):
        others = {MODEL_LABEL.get(m, m): ids[m] for m in ids if m != r["model"]}
        with col:
            render_result_column(r, others, stacked=stacked, wide=len(results) == 1)