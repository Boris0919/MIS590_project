#!/usr/bin/env python3
"""
generate_queries.py — 用 Gemini 為 Steam 遊戲批次生成「微調用查詢」(query, doc_text) 配對。

安裝：   pip install -U google-genai pandas pyarrow openpyxl
金鑰：   單一金鑰 → 環境變數 GEMINI_API_KEY（或放在 .env）。
         多組金鑰輪替 → --keys-file keys.txt（每行一組，# 開頭為註解），或環境變數 GEMINI_API_KEYS（逗號分隔）。
         keys.txt 與 .env 務必加進 .gitignore，不要推上共用 repo，也不要貼到聊天或群組。
         某組金鑰的每日額度用完時，會自動換下一組；--model 可給多個（逗號分隔，依序備援）。

常用指令：
  # 1) 先 dry-run，確認抽樣與 prompt 沒問題（不會呼叫 API）
  python generate_queries.py --input games_clean.parquet --n-games 20 --dry-run

  # 2) 試產 50 款（拿來和人工抽查比較品質）
  python generate_queries.py --input games_clean.parquet --n-games 50 --out pilot_gemini.jsonl

  # 3) 正式大批生成（斷線／額度用完後，重跑同一行指令即可自動續跑）
  python generate_queries.py --input games_clean.parquet --n-games 2000 --out queries_gemini.jsonl \
      --eval-queries eval_queries.txt --exclude-ids eval_pool_ids.txt

  # 4) 只重新整理輸出（重算「跨遊戲重複」並重新產生 *_clean.jsonl，不呼叫 API）
  python generate_queries.py --out queries_gemini.jsonl --finalize-only

輸出：
  <out>              所有生成的查詢（含未通過的，附 flags 方便檢查）
  <out 去掉 .jsonl>_clean.jsonl   只含通過自動檢查者，欄位：game_id, query, game_text, method, style, doc_version, model

重要原則：
  * 評估查詢（F 的 32 條）絕對不要放進 prompt 當範例。本程式只在「事後過濾」時用它們比對相似度。
  * game_text 保留完整 doc_text（含 Features），因為訓練文本必須和建 FAISS 索引時一致；
    但送給 LLM 的文字會去掉 Features 段落，避免它寫出沒區分力的查詢。
"""
import argparse, json, os, random, re, sys, time
from collections import Counter
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------- 設定
STYLE_SPEC = {
    "casual":   "first-person, conversational request a real player might type or say, 8-20 words "
                "(e.g. 'looking for something short I can finish in one evening').",
    "nontag":   "plain-language description of the premise / feel / what you do, 8-18 words, AVOIDING genre and "
                "tag words such as roguelike, FPS, RPG, open world, platformer, simulator "
                "(e.g. 'Rebuild a lighthouse keeper's routine on a storm-battered island').",
    "short":    "very short search, 3-6 words (e.g. 'boat racing with friends').",
    "tagstyle": "keyword-style search built from genre / mechanic words, 3-10 words, no full sentence "
                "(e.g. 'pixel art detective noir').",
}
LEN_RANGE = {"short": (3, 6), "tagstyle": (3, 10), "casual": (8, 22), "nontag": (8, 20)}
STYLE_NAMES = list(STYLE_SPEC)

SYSTEM_PROMPT = """You write realistic search queries for a Steam game search engine. They are used to train a \
semantic retrieval model.
For each game you are given, write one query per requested style. A query is what a player might type when \
looking for a game LIKE this one, without knowing its name.

STYLES
""" + "\n".join(f"- {k}: {v}" for k, v in STYLE_SPEC.items()) + """

RULES
1. English only. Never include the game's title, the developer's name, or distinctive character/place names.
2. Use only facts present in the given information. Do not invent features.
3. Do not copy more than 3 consecutive words from the description.
4. Make the game findable: avoid queries so generic they fit thousands of games ("fun game", "good indie game").
5. The queries for one game must emphasize different aspects (for example mood, mechanics, premise).
6. No questions starting with "what is"/"who is", no quotation marks, no emojis, no sexual content.
7. If the information is thin, still write queries from the genre, tags and premise.
8. The examples in the style list are illustrations only. Never reuse them.

OUTPUT: JSON only, exactly this shape:
{"results":[{"id":<int>,"queries":[{"style":"<requested style>","query":"<text>"}, ...]}, ...]}
Use the ids exactly as given. One entry per game, one query per requested style."""

STOP = set("a an the of to in on for and or with that this is are be it as at by from i my me you your we our while "
           "where when who what which can any some something game games play playing".split())
SOFTWARE_GENRES = {"Utilities", "Video Production", "Software Training", "Design & Illustration",
                   "Animation & Modeling", "Audio Production", "Web Publishing", "Photo Editing",
                   "Game Development", "Accounting", "Education"}
# 偏保守的成人內容關鍵字過濾（is_adult 欄位已證實不可靠）。寧可多刪幾款，也不要送進 LLM。
ADULT_RE = re.compile(r"\b(hentai|futanari|nsfw|porn\w*|erotic\w*|lewd|nude|nudity|sexual content|sex(?:y)?|"
                      r"18\+|adults? only|ecchi|uncensored|fetish|strip(?:per|tease|\s+poker))\b", re.I)

MAX_TRY = 3
MAX_CALLS_PER_BATCH = 10     # 單一批次（含拆批重試）最多呼叫幾次，避免無止盡重試
RETRY_PASS_DEPTH = 2


class DailyQuotaExceeded(Exception):
    pass


# ----------------------------------------------------------------------------- 文字工具
def toks(s):
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("-", " ")).split()


def content_words(s):
    return {w for w in toks(s) if w not in STOP}


def lcs_words(a, b):
    a, b = toks(a), toks(b)
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


def strip_features(doc_text):
    return re.split(r"\s+Features:", doc_text, maxsplit=1)[0].strip()


def extract_description(doc_text):
    m = re.search(r"Description:\s*(.*?)(?:\s+Features:|$)", doc_text, re.S)
    return m.group(1) if m else ""


def extract_name(doc_text):
    m = re.match(r"Title:\s*(.*?)\s*(?:\.\s+)?(?:Genres:|Tags:|Description:)", doc_text, re.S)
    return m.group(1).strip(" .") if m else ""


# ----------------------------------------------------------------------------- 資料與抽樣
def load_table(path):
    p = str(path).lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, keep_default_na=False)   # 避免遊戲名 "NULL" 被當成缺失值
    return pd.read_csv(path, keep_default_na=False)


def clean_pool(df, a):
    df = df[df[a.text_col].astype(str).str.len() > 40].copy()
    df = df.drop_duplicates(subset=[a.id_col])
    if "genres" in df.columns:
        df = df[~df["genres"].astype(str).apply(lambda g: any(x.strip() in SOFTWARE_GENRES for x in g.split(",")))]
    df = df[~df[a.text_col].astype(str).apply(lambda t: bool(ADULT_RE.search(t)))]
    if "is_adult" in df.columns:
        df = df[~df["is_adult"].astype(str).str.lower().isin(["true", "1"])]
    return df


def sample_games(df, a, exclude_ids):
    df = df[~df[a.id_col].isin(exclude_ids)].copy()
    df["_has_tags"] = df[a.text_col].str.contains(r"\bTags:", regex=True)
    if {"positive", "negative"} <= set(df.columns):
        rev = pd.to_numeric(df["positive"], errors="coerce").fillna(0) + pd.to_numeric(df["negative"], errors="coerce").fillna(0)
        df["_bucket"] = pd.qcut(rev.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    else:
        df["_bucket"] = "all"
    rng = random.Random(a.seed)
    groups = []
    for _, g in df.groupby(["_has_tags", "_bucket"]):
        ids = list(g.index); rng.shuffle(ids); groups.append(ids)
    picked, ptr = [], 0
    while len(picked) < a.n_games and any(ptr < len(g) for g in groups):   # 輪流從各分層抽，保持比例均衡
        for g in groups:
            if ptr < len(g) and len(picked) < a.n_games:
                picked.append(g[ptr])
        ptr += 1
    return df.loc[picked]


def build_records(df, a):
    recs = []
    for _, r in df.iterrows():
        gid = int(r[a.id_col]); text = str(r[a.text_col])
        name = str(r[a.name_col]) if a.name_col in df.columns else extract_name(text)
        styles = random.Random(f"{a.seed}:{gid}").sample(STYLE_NAMES, 3)   # 依 id 固定，續跑時風格不變
        recs.append(dict(id=gid, name=name, text=text, llm_text=strip_features(text),
                         desc=extract_description(text), styles=styles))
    return recs


# ----------------------------------------------------------------------------- 過濾
class Checker:
    def __init__(self, df, a, eval_queries):
        names = df[a.name_col].astype(str) if a.name_col in df.columns else df[a.text_col].map(extract_name)
        df_count = Counter()
        for n in names:
            df_count.update(set(toks(n)))
        self.name_df = df_count
        tag_count = Counter()
        for t in df[a.text_col].head(30000):
            m = re.search(r"Tags:\s*(.*?)\.\s+Description:", str(t), re.S)
            if m:
                tag_count.update(x.strip().lower().replace("-", " ") for x in m.group(1).split(",") if x.strip())
        self.tags = {t for t, c in tag_count.items() if c >= 5}
        self.eval_q = [(q, content_words(q)) for q in eval_queries]

    def tag_hits(self, q):
        w = toks(q); hit = set()
        for L in (3, 2, 1):
            for k in range(len(w) - L + 1):
                ph = " ".join(w[k:k + L])
                if ph in self.tags and not any(ph in h for h in hit):
                    hit.add(ph)
        return len(hit)

    def check(self, style, q, rec, siblings):
        flags = []
        n = len(toks(q)); lo, hi = LEN_RANGE[style]
        if not (lo <= n <= hi):
            flags.append(f"length({n})")
        qt = " ".join(toks(q)); nm = " ".join(toks(rec["name"]))
        if len(nm) >= 4 and re.search(rf"\b{re.escape(nm)}\b", qt):
            flags.append("name_in_query")
        else:
            rare = {w for w in toks(rec["name"]) if len(w) >= 4 and w not in STOP and self.name_df[w] <= 3}
            if rare & set(toks(q)):
                flags.append("name_token")
        if lcs_words(q, rec["desc"]) >= 5:
            flags.append("copy_desc")
        qc = content_words(q)
        if len(qc) < 2:
            flags.append("too_generic")
        if sum(ord(c) > 127 for c in q) / max(len(q), 1) > 0.05:
            flags.append("non_english")
        for other in siblings:
            oc = content_words(other)
            if qc and oc and len(qc & oc) / len(qc | oc) >= 0.6:
                flags.append("dup_in_game"); break
        if style == "nontag" and self.tag_hits(q) >= 3:
            flags.append("nontag_has_tags")
        for eq, ec in self.eval_q:
            if (qc and ec and len(qc & ec) / len(qc | ec) >= 0.5) or lcs_words(q, eq) >= 4:
                flags.append("similar_to_eval"); break
        return flags


def load_eval_queries(path):
    if not path:
        return []
    p = Path(path); txt = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        d = json.loads(txt)
        d = [q for v in d.values() for q in v] if isinstance(d, dict) else d
        return [str(x) for x in d]
    return [re.sub(r"^\s*\d+[.)、]\s*", "", ln).strip() for ln in txt.splitlines() if ln.strip()]


# ----------------------------------------------------------------------------- Gemini
def load_keys(a):
    try:
        from dotenv import load_dotenv; load_dotenv()
    except Exception:
        pass
    keys = []
    if a.keys_file:
        keys += [l.strip() for l in Path(a.keys_file).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
    if os.environ.get("GEMINI_API_KEYS"):
        keys += [k.strip() for k in os.environ["GEMINI_API_KEYS"].split(",") if k.strip()]
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            keys.append(os.environ[name].strip())
    keys = list(dict.fromkeys(keys))          # 去重並保持順序
    if not keys:
        sys.exit("找不到金鑰：請用 --keys-file、GEMINI_API_KEYS 或 GEMINI_API_KEY 提供（不要把金鑰寫進程式碼或推上 GitHub）。")
    return keys


def make_clients(keys):
    from google import genai
    return [genai.Client(api_key=k) for k in keys]


class NoKeysLeft(Exception):
    pass


class ModelOverloaded(Exception):
    pass


class KeyPool:
    """多組金鑰 × 多個模型的輪替。額度是「每個專案、每個模型」各自計算，所以記錄 (key, model) 是否用完。"""
    def __init__(self, clients, models, rpm):
        self.slots = [dict(client=c, label=f"key{i + 1}", last=0.0, cooldown=0.0, dead=False,
                           exhausted=set(), calls=0, streak={}) for i, c in enumerate(clients)]
        self.models, self.min_gap = models, 60.0 / rpm      # rpm 是「每組金鑰」的上限
        self.model_cool = {m: 0.0 for m in models}          # 模型過載（503）時的冷卻截止時間

    def acquire(self):
        avail = []
        for m in self.models:
            cands = [s for s in self.slots if not s["dead"] and m not in s["exhausted"]]
            if cands:
                avail.append((m, cands))
        if not avail:
            if all(s["dead"] for s in self.slots):
                raise NoKeysLeft("所有金鑰都無法使用，請檢查金鑰是否正確、是否已被停用。")
            raise DailyQuotaExceeded("所有金鑰與模型的每日額度都已用完")
        now = time.time()
        for m, cands in avail:                      # 依優先順序，先挑目前沒有在過載冷卻的模型
            if self.model_cool[m] <= now:
                break
        else:                                       # 全部都在冷卻 → 挑最快結束的
            m, cands = min(avail, key=lambda x: self.model_cool[x[0]])
        ready = lambda s: max(s["last"] + self.min_gap, s["cooldown"], self.model_cool[m])
        s = min(cands, key=ready)                   # 挑最快可以用的那一組
        wait = ready(s) - time.time()
        if wait > 0:
            time.sleep(wait)
        s["last"] = time.time(); s["calls"] += 1
        return s, m

    def overload(self, model, secs):
        self.model_cool[model] = time.time() + secs

    def exhaust(self, slot, model):
        slot["exhausted"].add(model)

    def cooldown(self, slot, secs):
        slot["cooldown"] = time.time() + secs

    def kill(self, slot):
        slot["dead"] = True


def call_model(client, model, prompt, temperature):
    from google.genai import types
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=temperature,
                                           response_mime_type="application/json", max_output_tokens=8192))
    usage = getattr(resp, "usage_metadata", None)
    return (resp.text or ""), int(getattr(usage, "total_token_count", 0) or 0)


def build_prompt(recs):
    blocks = []
    for r in recs:
        blocks.append(f"### GAME id={r['id']}\n{r['llm_text']}\nRequested styles: {', '.join(r['styles'])}")
    return "Write the queries for these games.\n\n" + "\n\n".join(blocks)


def parse_result(text, recs):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except Exception:
            return {}
    by_id = {r["id"]: r for r in recs}
    out = {}
    items = data.get("results", data) if isinstance(data, dict) else data
    for it in items if isinstance(items, list) else []:
        try:
            gid = int(it["id"])
        except Exception:
            continue
        if gid not in by_id:
            continue
        seen, qs = set(), []
        for q in it.get("queries", []):
            st, qq = str(q.get("style", "")).strip().lower(), str(q.get("query", "")).strip().strip('"')
            if st in by_id[gid]["styles"] and st not in seen and qq:
                seen.add(st); qs.append((st, qq))
        if qs:
            out[gid] = qs
    return out


class Ctx:
    pass


def parse_retry_delay(msg):
    m = re.search(r"retry(?:Delay|\s+in)\D{0,12}(\d+(?:\.\d+)?)\s*s", msg, re.I)
    return float(m.group(1)) if m else None


def run_batch(ctx, recs, depth=0):
    """回傳 {game_id: {"qs": [(style, query), ...], "model": 實際使用的模型}}。
    額度用完（每日額度、或連續多次 429）時不再重試該組金鑰；全部用完就丟出 DailyQuotaExceeded 結束。"""
    prompt = build_prompt(recs)
    attempt = 0
    while attempt < MAX_TRY:
        if ctx.calls_in_batch >= MAX_CALLS_PER_BATCH:
            print("  ✗ 這一批已重試太多次，先跳過（下次執行會再處理）", file=sys.stderr)
            return {}
        slot, model = ctx.pool.acquire()          # 額度全用完時會丟出 DailyQuotaExceeded / NoKeysLeft
        ctx.calls_in_batch += 1
        try:
            text, toks_used = call_model(slot["client"], model, prompt, ctx.temperature)
            slot["streak"][model] = 0
            ctx.overload_streak = 0
            ctx.tokens += toks_used
            parsed = parse_result(text, recs)
            if parsed:
                out = {gid: {"qs": qs, "model": model} for gid, qs in parsed.items()}
                missing = [r for r in recs if r["id"] not in out]
                if missing and depth < RETRY_PASS_DEPTH:
                    out.update(run_batch(ctx, missing, depth + 1))
                return out
            err = "回傳空白或 JSON 格式錯誤"
        except (DailyQuotaExceeded, NoKeysLeft, ModelOverloaded):
            raise
        except Exception as e:
            msg = str(e); low = msg.lower().replace(" ", "").replace("_", "")
            if "api_key_invalid" in low or "apikeynotvalid" in low or "permission_denied" in low or "403" in msg:
                ctx.pool.kill(slot)
                print(f"  · {slot['label']} 金鑰無效或被拒絕，已停用：{msg[:100]}", file=sys.stderr)
                continue
            if ("503" in msg or "UNAVAILABLE" in msg or "high demand" in msg.lower() or "overloaded" in msg.lower()):
                # 模型暫時過載（不是你的額度問題）：退避後再試，不拆批、不計入失敗次數；有備援模型會優先改用
                ctx.overload_streak += 1
                if ctx.overload_streak > ctx.max_overload:
                    raise ModelOverloaded(f"模型持續過載（連續 {ctx.overload_streak - 1} 次）")
                wait = min(15 * 2 ** (ctx.overload_streak - 1), 120) + random.uniform(0, 5)
                ctx.pool.overload(model, wait)
                ctx.calls_in_batch -= 1
                print(f"  · {model} 目前需求過高（503），{wait:.0f} 秒後再試"
                      f"（連續 {ctx.overload_streak}/{ctx.max_overload}）", file=sys.stderr)
                continue
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                delay = parse_retry_delay(msg)
                streak = slot["streak"][model] = slot["streak"].get(model, 0) + 1
                daily = ("perday" in low or "daily" in low or "limit:0" in low or (delay is not None and delay > 300))
                if daily or streak >= ctx.max_429:
                    ctx.pool.exhaust(slot, model)      # 不再重試這組；換下一組，全部用完就結束
                    why = "每日額度用完" if daily else f"連續 {streak} 次 429，視為額度用完"
                    print(f"  · {slot['label']} 的 {model}：{why}，不再重試這組", file=sys.stderr)
                else:
                    ctx.pool.cooldown(slot, min((delay or 63) + 2, 90))
                    print(f"  · {slot['label']} 每分鐘限流，休息後再試（{streak}/{ctx.max_429}）", file=sys.stderr)
                continue                                # 429 不計入一般失敗次數，終止條件由 streak 控制
            err = msg[:160]
            time.sleep(2 ** (attempt + 1))
        attempt += 1
        print(f"  ! 第 {attempt}/{MAX_TRY} 次失敗（{len(recs)} 款）：{err}", file=sys.stderr)
    if len(recs) > 1:                       # 整批一直失敗 → 對半拆開再試，找出有問題的單一遊戲
        mid = len(recs) // 2
        left = run_batch(ctx, recs[:mid], depth)
        left.update(run_batch(ctx, recs[mid:], depth))
        return left
    print(f"  ✗ 放棄 id={recs[0]['id']}（{recs[0]['name']}）", file=sys.stderr)
    return {}


# ----------------------------------------------------------------------------- 輸出與整理
def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def finalize(out_path):
    rows = read_jsonl(out_path)
    seen, cleaned = set(), []
    for r in rows:
        key = " ".join(toks(r["query"]))
        flags = [f for f in r.get("flags", []) if f != "dup_across_games"]
        if key in seen:
            flags.append("dup_across_games")
        seen.add(key)
        r["flags"], r["auto_pass"] = flags, not flags
        if r["auto_pass"]:
            cleaned.append({k: r.get(k) for k in ("game_id", "query", "game_text", "method", "style", "doc_version", "model")})
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    clean_path = re.sub(r"\.jsonl$", "", str(out_path)) + "_clean.jsonl"
    with open(clean_path, "w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    if df.empty:
        print("尚無資料。"); return
    print(f"\n=== 統計 ===\n遊戲數 {df.game_id.nunique()}｜查詢數 {len(df)}｜通過 {len(cleaned)}（{len(cleaned)/len(df):.1%}）")
    print(df.groupby("style").agg(n=("query", "size"), pass_rate=("auto_pass", "mean")).round(2).to_string())
    print("未通過原因：", dict(Counter(f.split("(")[0] for fl in df["flags"] for f in fl)))
    print(f"→ 乾淨版：{clean_path}")


# ----------------------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser(description="用 Gemini 為 Steam 遊戲生成微調用查詢")
    ap.add_argument("--input", help="完整遊戲資料（parquet / xlsx / csv）")
    ap.add_argument("--out", default="queries_gemini.jsonl")
    ap.add_argument("--n-games", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=10, help="每次請求處理幾款遊戲")
    ap.add_argument("--model", default="gemini-3.6-flash",
                    help="模型 ID，可用逗號給多個作為備援順序，例如 gemini-3.6-flash,gemini-3.8-flash。"
                         "若報錯找不到模型，請到 AI Studio 確認目前可用的模型名稱")
    ap.add_argument("--keys-file", help="金鑰清單檔（每行一組；# 開頭為註解）。用完一組自動換下一組")
    ap.add_argument("--max-429", type=int, default=3,
                    help="同一組金鑰＋模型連續遇到幾次 429 就視為額度用完、不再重試（預設 3）")
    ap.add_argument("--max-overload", type=int, default=8,
                    help="連續遇到幾次 503（模型需求過高）才停止；每次會先等待，等待時間逐次加長（約 15→120 秒），預設 8")
    ap.add_argument("--max-fail-batches", type=int, default=3, help="連續幾批完全沒有產出就停止（預設 3）")
    ap.add_argument("--rpm", type=float, default=8, help="「每組金鑰」每分鐘請求數上限（免費額度偏低，保守設定）")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--id-col", default="app_id"); ap.add_argument("--text-col", default="doc_text")
    ap.add_argument("--name-col", default="name")
    ap.add_argument("--doc-version", default="v1", help="doc_text 的版本標記；A 之後若改文本，請更新這個值")
    ap.add_argument("--eval-queries", help="F 凍結的評估查詢（txt 每行一條，或 json）。只用於事後過濾，不會送給 LLM")
    ap.add_argument("--exclude-ids", help="要排除的 app_id 清單（每行一個），例如評估候選池的遊戲")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--finalize-only", action="store_true")
    a = ap.parse_args()

    if a.finalize_only:
        finalize(a.out); return
    if not a.input:
        sys.exit("請提供 --input")

    df = load_table(a.input)
    pool = clean_pool(df, a)
    exclude = set()
    if a.exclude_ids:
        exclude = {int(x) for x in Path(a.exclude_ids).read_text().split() if x.strip().isdigit()}
    picked = sample_games(pool, a, exclude)
    recs = build_records(picked, a)
    print(f"資料 {len(df)} 筆 → 過濾後 {len(pool)} 筆 → 本次抽樣 {len(recs)} 款（排除 {len(exclude)} 款）")

    done = {r["game_id"] for r in read_jsonl(a.out)}
    todo = [r for r in recs if r["id"] not in done]
    print(f"已完成 {len(recs) - len(todo)} 款，待處理 {len(todo)} 款")
    if a.dry_run:
        print("\n--- 第一批 prompt 預覽 ---\n" + build_prompt(todo[:a.batch_size])); return
    if not todo:
        finalize(a.out); return

    checker = Checker(pool, a, load_eval_queries(a.eval_queries))
    keys = load_keys(a)
    models = [m.strip() for m in a.model.split(",") if m.strip()]
    ctx = Ctx(); ctx.pool = KeyPool(make_clients(keys), models, a.rpm); ctx.temperature, ctx.tokens = a.temperature, 0
    ctx.max_429, ctx.calls_in_batch = a.max_429, 0
    ctx.max_overload, ctx.overload_streak = a.max_overload, 0
    print(f"已載入 {len(keys)} 組金鑰｜模型優先順序：{' → '.join(models)}｜每組 {a.rpm:g} RPM，合計約 {a.rpm * len(keys):g} RPM")
    t0 = time.time()
    try:
        fail_streak = 0
        with open(a.out, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), a.batch_size):
                batch = todo[i:i + a.batch_size]
                ctx.calls_in_batch = 0
                got = run_batch(ctx, batch)
                fail_streak = 0 if got else fail_streak + 1
                for r in batch:
                    entry = got.get(r["id"], {"qs": [], "model": models[0]})
                    qs, used_model = entry["qs"], entry["model"]
                    for st, q in qs:
                        flags = checker.check(st, q, r, [o for s2, o in qs if o != q])
                        f.write(json.dumps(dict(game_id=r["id"], query=q, game_text=r["text"], method="llm", style=st,
                                                doc_version=a.doc_version, model=used_model, auto_pass=not flags,
                                                flags=flags), ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{min(i + a.batch_size, len(todo))}/{len(todo)}] 已用 {time.time() - t0:.0f}s，累計 token {ctx.tokens}")
                if fail_streak >= a.max_fail_batches:
                    print(f"\n連續 {fail_streak} 批完全沒有產出，先停止以免浪費請求。進度已保存，請檢查錯誤訊息後重跑。", file=sys.stderr)
                    break
    except DailyQuotaExceeded:
        print("\n所有金鑰的今日免費額度都已用完。進度已保存；台灣時間下午 4:00（太平洋時間午夜）額度重置後，重跑同一行指令會自動續跑。", file=sys.stderr)
    except NoKeysLeft as e:
        print(f"\n{e} 進度已保存。", file=sys.stderr)
    except ModelOverloaded as e:
        print(f"\n{e}，先停止。進度已保存；這不是額度問題，稍後（或換個時段）重跑同一行指令即可。", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n已中斷，進度已保存，重跑同一行指令即可續跑。", file=sys.stderr)
    print("各組金鑰的請求次數：", {sl["label"]: sl["calls"] for sl in ctx.pool.slots},
          "｜已用完：", {sl["label"]: sorted(sl["exhausted"]) for sl in ctx.pool.slots if sl["exhausted"]})
    finalize(a.out)
    failed = [r["id"] for r in recs if r["id"] not in {x["game_id"] for x in read_jsonl(a.out)}]
    if failed:
        Path(str(a.out) + ".failed.txt").write_text("\n".join(map(str, failed)))
        print(f"{len(failed)} 款沒有產出，已列在 {a.out}.failed.txt（重跑會自動重試）")


if __name__ == "__main__":
    main()