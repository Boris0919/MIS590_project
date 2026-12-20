#!/usr/bin/env python3
"""
prepare_training_data.py — 把 generate_queries.py 產生的 *_clean.jsonl 整理成可訓練的資料集。

做的事（依序）：
  1. 排除「評估候選池」的遊戲（--exclude-ids）。
  2. 用 embedding 相似度，剔除和 F 的評估查詢太像的訓練查詢（--eval-queries，--sim-threshold）。
     並印出最像的 N 組配對，讓你人工檢查門檻是否合理。
  3. 「以遊戲為單位」切成 train / val（依有無 tags 分層），避免同一款遊戲同時出現在兩邊。
  4. 產生驗證用的 IR 檔（val_ir.json）：驗證查詢、語料庫（驗證遊戲 + 干擾遊戲）、標準答案。
     干擾遊戲只從「不在訓練集、不在評估候選池」的遊戲裡抽。

用法（Colab 或本機皆可）：
  pip install -U sentence-transformers pandas pyarrow
  python prepare_training_data.py --clean queries_gemini_clean.jsonl \
      --eval-queries eval_queries.txt --exclude-ids eval_pool_ids.txt \
      --games ../data/games_clean.parquet --outdir data_out

輸出（--outdir）：train.jsonl, val.jsonl, val_ir.json, report.txt
"""
import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path

import pandas as pd


def load_eval_queries(path):
    p = Path(path); txt = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        d = json.loads(txt); d = [q for v in d.values() for q in v] if isinstance(d, dict) else d
        return [str(x) for x in d]
    return [re.sub(r"^\s*\d+[.)、]\s*", "", ln).strip() for ln in txt.splitlines() if ln.strip()]


def embed_filter(df, eval_qs, model_name, threshold, show):
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer(model_name)
    uq = df["query"].drop_duplicates().tolist()
    e_tr = model.encode(uq, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    e_ev = model.encode(eval_qs, batch_size=64, normalize_embeddings=True)
    sims = e_tr @ e_ev.T
    best, arg = sims.max(axis=1), sims.argmax(axis=1)
    info = {q: (float(b), eval_qs[int(a)]) for q, b, a in zip(uq, best, arg)}
    pct = np.percentile(best, [50, 90, 99, 100])
    print(f"  已載入評估查詢 {len(eval_qs)} 條、不重複訓練查詢 {len(uq)} 句")
    if len(eval_qs) < 20:
        print("  ！警告：評估查詢少於 20 條，請確認 eval_queries.txt 是否正確（應為 32 行，沒有標題行）。")
    print("  超過各門檻的訓練查詢數： " + "｜".join(f"≥{t:.2f}: {int((best >= t).sum())}" for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85)))
    print(f"  與評估查詢的最大 cosine：中位 {pct[0]:.2f}｜P90 {pct[1]:.2f}｜P99 {pct[2]:.2f}｜最大 {pct[3]:.2f}")
    top = sorted(info.items(), key=lambda kv: -kv[1][0])[:show]
    print(f"  --- 最像評估查詢的前 {len(top)} 組（請人工看一下門檻 {threshold} 是否合理）---")
    for q, (s, e) in top:
        print(f"  {s:.2f} | 訓練：{q}\n       | 評估：{e}")
    drop = {q for q, (s, _) in info.items() if s >= threshold}
    return df[~df["query"].isin(drop)], len(drop), pct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="generate_queries.py 產生的 *_clean.jsonl")
    ap.add_argument("--eval-queries"); ap.add_argument("--exclude-ids")
    ap.add_argument("--games", help="完整遊戲資料（parquet），用來抽干擾遊戲；省略則驗證語料庫只有驗證遊戲")
    ap.add_argument("--id-col", default="app_id"); ap.add_argument("--text-col", default="doc_text")
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="用來算相似度的 embedding 模型（用未微調的）")
    ap.add_argument("--sim-threshold", type=float, default=0.80)
    ap.add_argument("--show", type=int, default=20, help="印出最像的前 N 組配對")
    ap.add_argument("--no-embed", action="store_true", help="跳過 embedding 相似度過濾（只做字面過濾時用）")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--n-distractors", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--outdir", default="data_out")
    a = ap.parse_args()

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    log = []
    def say(s):
        print(s); log.append(s)

    df = pd.read_json(a.clean, lines=True, dtype={"game_text": str})
    for c in ("method", "style", "doc_version", "model"):      # 欄位缺漏時補預設值，避免中途出錯
        if c not in df.columns:
            df[c] = "unknown"
    say(f"讀入 {len(df)} 筆、{df.game_id.nunique()} 款遊戲；doc_version={dict(Counter(df.doc_version))}；model={dict(Counter(df.model))}")
    if df.doc_version.nunique() > 1:
        say("！警告：資料混有多個 doc_version，請確認訓練文本版本一致。")

    pool = set()
    if a.exclude_ids:
        pool = {int(x) for x in Path(a.exclude_ids).read_text().split() if x.strip().isdigit()}
        n0 = df.game_id.nunique()
        df = df[~df.game_id.isin(pool)]
        say(f"排除評估候選池 {len(pool)} 款 → 訓練資料遊戲數 {n0} → {df.game_id.nunique()}")

    if a.eval_queries and not a.no_embed:
        say("embedding 相似度過濾：")
        n0 = len(df)
        df, ndrop, _ = embed_filter(df, load_eval_queries(a.eval_queries), a.model, a.sim_threshold, a.show)
        say(f"  剔除過於相似的查詢 {ndrop} 句（cosine ≥ {a.sim_threshold}）：{n0} → {len(df)} 筆")
    elif a.eval_queries:
        say("（已跳過 embedding 相似度過濾）")

    df = df.drop_duplicates(subset=["game_id", "query"]).reset_index(drop=True)
    df["has_tags"] = df["game_text"].str.contains(r"\bTags:", regex=True)

    # 以遊戲為單位切分，依有無 tags 分層
    rng = random.Random(a.seed)
    val_ids = set()
    games = df.drop_duplicates("game_id")[["game_id", "has_tags"]]
    for _, g in games.groupby("has_tags"):
        ids = sorted(g.game_id.tolist()); rng.shuffle(ids)
        val_ids.update(ids[:max(1, int(len(ids) * a.val_frac))])
    val = df[df.game_id.isin(val_ids)]; train = df[~df.game_id.isin(val_ids)]
    assert not (set(train.game_id) & set(val.game_id))
    say(f"切分（以遊戲為單位）：train {len(train)} 筆 / {train.game_id.nunique()} 款｜val {len(val)} 筆 / {val.game_id.nunique()} 款")
    say(f"  train 風格：{dict(Counter(train['style']))}｜有 tags 比例 {train.has_tags.mean():.0%}（val {val.has_tags.mean():.0%}）")

    cols = ["game_id", "query", "game_text", "method", "style", "doc_version", "model"]
    for name, d in (("train", train), ("val", val)):
        d[cols].to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)

    # 驗證用 IR 檔
    corpus = {str(g): t for g, t in zip(val.game_id, val.game_text)}
    if a.games:
        gm = pd.read_parquet(a.games) if a.games.endswith(".parquet") else pd.read_excel(a.games, keep_default_na=False)
        banned = set(train.game_id) | val_ids | pool
        cand = gm[~gm[a.id_col].isin(banned)]
        cand = cand.sample(min(a.n_distractors, len(cand)), random_state=a.seed)
        corpus.update({str(i): t for i, t in zip(cand[a.id_col], cand[a.text_col])})
        say(f"驗證語料庫：{val.game_id.nunique()} 款驗證遊戲 + {len(cand)} 款干擾遊戲（不在訓練集、不在評估候選池）")
    else:
        say("！未提供 --games：驗證語料庫只有驗證遊戲，任務太簡單，指標會偏高，只適合看趨勢。")
    queries = {f"v{i}": q for i, q in enumerate(val["query"])}
    relevant = {f"v{i}": [str(g)] for i, g in enumerate(val["game_id"])}
    (out / "val_ir.json").write_text(json.dumps(dict(queries=queries, corpus=corpus, relevant_docs=relevant),
                                                ensure_ascii=False), encoding="utf-8")
    (out / "report.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"完成 → {out}/（train.jsonl, val.jsonl, val_ir.json, report.txt）")


if __name__ == "__main__":
    main()