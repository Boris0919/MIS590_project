"""
Steam 語意檢索系統 — A（資料工程）前處理腳本

輸入：Kaggle "Steam Games Dataset" (fronkongames) 的 games.json
輸出：
  games_clean.parquet         全部清洗後資料（給 B / C / D / E 用）
  games_clean_sample.parquet  隨機 2,000 筆小樣本（給大家 W1 先測試用）
  eda_report.txt              簡單 EDA 統計（W2 任務）

用法：
  pip install pandas pyarrow langdetect tqdm ijson
  python preprocess.py --input games.json --outdir data/
  # 想快速試跑：加 --limit 5000
"""

import argparse
import html
import json
import os
import re
import unicodedata

import pandas as pd

try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0  # 讓語言偵測結果固定
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **_):
        return x

# ---------------------------------------------------------------- 設定
MAX_TAGS = 10            # tags 依玩家投票數排序，只取前 N 個（後面的常是雜訊）
MIN_DESC_WORDS = 5       # 簡介少於幾個字視為不完整
MULTIPLAYER_CATS = {     # 有任一個 category 就算多人遊戲（給 E 做篩選）
    "Multi-player", "Online PvP", "LAN PvP", "Shared/Split Screen PvP",
    "Co-op", "Online Co-op", "LAN Co-op", "Shared/Split Screen Co-op",
    "Shared/Split Screen", "Cross-Platform Multiplayer", "MMO",
}
ADULT_TAGS = {"Sexual Content", "Nudity", "NSFW", "Hentai"}
# Steam 上的「軟體／影片」類別，不是遊戲
NON_GAME_GENRES = {
    "Utilities", "Design & Illustration", "Animation & Modeling", "Video Production",
    "Audio Production", "Photo Editing", "Software Training", "Web Publishing",
    "Education", "Accounting", "Game Development", "Movie", "Documentary",
    "Episodic", "Short", "Tutorial", "360 Video",
}
# 這兩個不算玩法類型，判斷時忽略（只有 Free To Play + Utilities 仍視為軟體）
NEUTRAL_GENRES = {"Free To Play", "Early Access"}


def is_non_game(genres) -> bool:
    """genres（扣掉 Free To Play / Early Access 後）全部都是軟體類別 → 不是遊戲。
    只要還有一個遊戲類別（如 Education + Puzzle），就保留。沒有 genres 的也保留。"""
    core = set(genres) - NEUTRAL_GENRES
    return bool(core) and core <= NON_GAME_GENRES

TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+")
WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------- 清洗工具
def clean_text(text) -> str:
    """去 HTML 標籤、HTML entity、網址、控制字元、多餘空白。"""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    return WS_RE.sub(" ", text).strip()


def ascii_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def is_english(text: str) -> bool:
    """
    判斷簡介是否為英文。
    先用 ASCII 比例快速排除中日韓俄文等，再用 langdetect 排除德法西文等拉丁語系。
    注意：這裡是「整筆去除非英文遊戲」，而不是把非英文字元刪掉。
    """
    if ascii_ratio(text) < 0.9:
        return False
    if not HAS_LANGDETECT:
        return True
    try:
        return detect(text) == "en"
    except Exception:
        return False


def to_list(x) -> list:
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    if isinstance(x, str) and x.strip():
        return [i.strip() for i in x.split(",") if i.strip()]
    return []


def top_tags(tags) -> list:
    """games.json 的 tags 是 {tag: 投票數}，依票數由高到低取前 MAX_TAGS 個。"""
    if isinstance(tags, dict):
        ordered = sorted(tags.items(), key=lambda kv: kv[1], reverse=True)
        return [t for t, _ in ordered[:MAX_TAGS]]
    return to_list(tags)[:MAX_TAGS]


def build_doc_text(name, desc, tags, genres, categories) -> str:
    """
    組成給 BM25 / SBERT 用的結構化文本。
    MiniLM 最多吃 256 tokens（預設會截斷），所以把最重要的資訊放前面：
    名稱 → 類型 → 標籤 → 簡介 → 類別（Single-player 這類比較不重要，放最後）
    """
    parts = [f"Title: {name}."]
    if genres:
        parts.append(f"Genres: {', '.join(genres)}.")
    if tags:
        parts.append(f"Tags: {', '.join(tags)}.")
    parts.append(f"Description: {desc}")
    if categories:
        parts.append(f"Features: {', '.join(categories)}.")
    return " ".join(parts)


def parse_year(date_str):
    m = re.search(r"(19|20)\d{2}", str(date_str or ""))
    return int(m.group()) if m else None


def iter_games(path, limit=None):
    """
    一筆一筆讀 games.json（格式：{"app_id": {...}, ...}），不把整個檔案載入記憶體。
    需要 ijson；沒裝的話退回 json.load（需要 4–6 GB 記憶體）。
    """
    try:
        import ijson
    except ImportError:
        print("⚠ 未安裝 ijson，改用 json.load 整檔讀入（很吃記憶體）。建議：pip install ijson")
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        for i, item in enumerate(raw.items()):
            if limit and i >= limit:
                return
            yield item
        return

    print("串流讀取 JSON 中…")
    with open(path, "rb") as f:
        for i, item in enumerate(ijson.kvitems(f, "")):
            if limit and i >= limit:
                return
            yield item


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="games.json 路徑")
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--limit", type=int, default=None, help="只處理前 N 筆（測試用）")
    ap.add_argument("--sample", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    stats = {"原始筆數": 0}
    drop = {"缺名稱": 0, "缺簡介/過短": 0, "不支援英文": 0, "簡介非英文": 0, "非遊戲軟體": 0}
    rows = []

    for app_id, g in tqdm(iter_games(args.input, args.limit), desc="清洗"):
        stats["原始筆數"] += 1
        name = clean_text(g.get("name"))
        if not name:
            drop["缺名稱"] += 1
            continue

        desc = clean_text(g.get("short_description"))
        if len(desc.split()) < MIN_DESC_WORDS:
            drop["缺簡介/過短"] += 1
            continue

        langs = to_list(g.get("supported_languages"))
        if langs and not any("english" in l.lower() for l in langs):
            drop["不支援英文"] += 1
            continue

        if not is_english(desc):
            drop["簡介非英文"] += 1
            continue

        genres = to_list(g.get("genres"))
        if is_non_game(genres):
            drop["非遊戲軟體"] += 1
            continue

        tags = top_tags(g.get("tags"))
        categories = to_list(g.get("categories"))
        price = float(g.get("price") or 0.0)

        rows.append({
            "app_id": int(app_id),
            "name": name,
            "short_description": desc,
            "tags": tags,
            "genres": genres,
            "categories": categories,
            "doc_text": build_doc_text(name, desc, tags, genres, categories),
            # ---- 以下給 E 做篩選與顯示 ----
            "price": price,
            "is_free": price == 0.0,
            "is_multiplayer": bool(MULTIPLAYER_CATS & set(categories)),
            "is_adult": int(g.get("required_age") or 0) >= 18 or bool(ADULT_TAGS & set(tags)),
            "required_age": int(g.get("required_age") or 0),
            "release_date": g.get("release_date") or "",
            "release_year": parse_year(g.get("release_date")),
            "header_image": g.get("header_image") or "",
            "store_url": f"https://store.steampowered.com/app/{app_id}",
            "positive": int(g.get("positive") or 0),
            "negative": int(g.get("negative") or 0),
        })

    df = pd.DataFrame(rows)
    before = len(df)
    # 同名同簡介的重複上架（如 Demo、不同區版本）只留評價數最多的一筆
    df = (df.assign(_n=df.positive + df.negative)
            .sort_values("_n", ascending=False)
            .drop_duplicates(subset=["name", "short_description"])
            .drop(columns="_n")
            .sort_values("app_id")
            .reset_index(drop=True))
    drop["重複"] = before - len(df)
    df["release_year"] = df["release_year"].astype("Int64")

    out_full = os.path.join(args.outdir, "games_clean.parquet")
    out_sample = os.path.join(args.outdir, "games_clean_sample.parquet")
    df.to_parquet(out_full, index=False)
    df.sample(min(args.sample, len(df)), random_state=42).to_parquet(out_sample, index=False)

    # ---------------- EDA
    wlen = df["doc_text"].str.split().str.len()
    lines = [
        "=== 清洗統計 ===",
        f"原始筆數: {stats['原始筆數']:,}",
        *[f"  去除 {k}: {v:,}" for k, v in drop.items()],
        f"最終筆數: {len(df):,}",
        "",
        "=== doc_text 長度（以空白分詞，約略 = token 數 x 0.75）===",
        wlen.describe().round(1).to_string(),
        f"超過 200 字（可能被 MiniLM 256 token 截斷）: {(wlen > 200).mean():.1%}",
        "",
        "=== 欄位分布 ===",
        f"免費遊戲: {df.is_free.mean():.1%}",
        f"多人遊戲: {df.is_multiplayer.mean():.1%}",
        f"成人內容: {df.is_adult.mean():.1%}",
        f"沒有任何 tag: {(df.tags.str.len() == 0).mean():.1%}",
        "",
        "=== 最常見 Genres ===",
        df.explode("genres")["genres"].value_counts().head(15).to_string(),
        "",
        "=== 最常見 Tags ===",
        df.explode("tags")["tags"].value_counts().head(20).to_string(),
    ]
    report = "\n".join(lines)
    with open(os.path.join(args.outdir, "eda_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\n已輸出：{out_full}\n       {out_sample}")
    if not HAS_LANGDETECT:
        print("⚠ 未安裝 langdetect，只用 ASCII 比例判斷英文，德法西文可能會混進來。")


if __name__ == "__main__":
    main()
