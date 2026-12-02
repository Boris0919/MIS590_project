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


def render_game_card(g: dict, also_in_other: bool = False) -> None:
    """[2] The only place that reads result fields. Edit here if the API's
    result fields change."""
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
    if also_in_other:
        badge_html += '<span class="gs-badge both">🔁 in both lists</span>'

    full_desc = g.get("description") or ""
    desc = html.escape(short_text(full_desc)) if full_desc else "<i>No description</i>"

    with st.container(border=True):
        img_col, text_col = st.columns([2, 3])
        with img_col:
            st.markdown(cover_html, unsafe_allow_html=True)
        with text_col:
            st.markdown(
                f'<p class="gs-title"><span class="gs-rank">#{g.get("rank", "-")}</span>{name}</p>'
                f'<div class="gs-badges">{badge_html}</div>'
                f'<p class="gs-desc" title="{html.escape(full_desc)}">{desc}</p>',
                unsafe_allow_html=True,
            )
            if g.get("steam_url"):
                st.link_button("🛒 View on Steam", g["steam_url"], use_container_width=True)
        st.caption(f"game_id: {g.get('game_id', '-')}")


def render_result_column(result: dict, other_ids: set) -> None:
    st.markdown(f"### {MODEL_LABEL.get(result['model'], result['model'])}")
    if not result["ok"]:
        st.error(result["error"])
        return

    data = result["data"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Results", data.get("total", 0))
    m2.metric("Server", f"{data.get('latency_ms', 0)} ms")
    m3.metric("Round trip", f"{result['rtt_ms']} ms")

    games = data.get("results", [])
    if not games:
        st.info("No results found. Try different wording.")
    for g in games:
        render_game_card(g, also_in_other=g.get("game_id") in other_ids)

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
    mode = st.radio("Mode", ["Compare two models", "Single model"])
    if mode == "Compare two models":
        left_model = st.selectbox("Left model", MODELS, index=0, format_func=MODEL_LABEL.get)
        right_model = st.selectbox("Right model", MODELS, index=1, format_func=MODEL_LABEL.get)
    else:
        left_model = st.selectbox("Model", MODELS, index=0, format_func=MODEL_LABEL.get)
        right_model = None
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

if submitted:
    if not query.strip():
        st.warning("Please enter a query.")
        st.stop()
    if right_model is not None and right_model == left_model:
        st.warning("Left and right models are the same; pick two different models to compare.")

    models = [left_model] + ([right_model] if right_model else [])

    # One request per model, sent in parallel so the comparison is fair and fast.
    with st.spinner("Searching..."):
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            futures = [pool.submit(call_search, api_url, query.strip(), m, top_k, filters)
                       for m in models]
            results = [f.result() for f in futures]

    if filters:
        st.caption("Active filters: " + ", ".join(f"{k}={v}" for k, v in filters.items()))

    if len(results) == 1:
        render_result_column(results[0], other_ids=set())
    else:
        left, right = results
        ids_l, ids_r = result_ids(left), result_ids(right)
        if left["ok"] and right["ok"]:
            st.info(
                f"Overlap: {len(ids_l & ids_r)} game(s) appear in both lists. "
                "Scores are not comparable across models (different scales); compare by rank."
            )
        col_l, col_r = st.columns(2)
        with col_l:
            render_result_column(left, other_ids=ids_r)
        with col_r:
            render_result_column(right, other_ids=ids_l)