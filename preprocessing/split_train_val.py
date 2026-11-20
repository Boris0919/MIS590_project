"""
Steam 語意檢索系統 — A（資料工程）W3：切分訓練／驗證集並檢查資料洩漏

輸入：D 產生的訓練配對（每列一個「查詢 → 相關遊戲」）
      支援 .csv / .jsonl / .json / .parquet，欄位至少要有：
        query   使用者查詢（英文）
        app_id  對應遊戲的 app_id（正例）
      欄位名稱不同可用 --query-col / --id-col 指定。

做三件事：
  1. 依「遊戲」切分（同一款遊戲的所有查詢只會出現在 train 或 val 其中一邊）
     → 驗證集測的是「沒看過的遊戲」，分數才不會虛高
     → 依主要 genre 分層，train / val 的類型比例一致
  2. 檢查資料洩漏
     (a) 同一款遊戲同時出現在 train 和 val
     (b) 同一句查詢（正規化後）同時出現在 train 和 val
     (c) 訓練查詢和 F 的評估查詢太像（字詞重疊 Jaccard ≥ 門檻）→ 從訓練資料移除
     (d) app_id 不存在於清洗後資料
  3. 輸出 train / val 檔與檢查報告

用法（在 repo 最外層執行）：
  python preprocessing/split_train_val.py --pairs finetune/train_pairs.csv
  python preprocessing/split_train_val.py --pairs finetune/train_pairs.csv --eval-queries eval/queries.csv
"""

import argparse
import json
import os
import re

import pandas as pd

STOP = {"a", "an", "the", "with", "and", "or", "of", "in", "on", "for", "to", "game", "games",
        "that", "is", "are", "where", "you", "your", "i", "want", "looking", "some", "like", "about"}


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return pd.DataFrame(obj if isinstance(obj, list) else obj.get("data", obj))
    if ext == ".txt":
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame({"query": [l.strip() for l in f if l.strip()]})
    raise ValueError(f"不支援的格式：{ext}")


def norm(q):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(q).lower())).strip()


def tokens(q):
    return {w for w in norm(q).split() if w not in STOP and len(w) > 1}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="D 的訓練配對檔")
    ap.add_argument("--games", default="data/games_clean.parquet")
    ap.add_argument("--eval-queries", default=None, help="F 凍結的評估查詢集（選用，強烈建議）")
    ap.add_argument("--query-col", default="query")
    ap.add_argument("--id-col", default="app_id")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--sim-threshold", type=float, default=0.6,
                    help="訓練查詢與評估查詢的字詞重疊 ≥ 此值就移除")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="finetune/split")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    log = []

    def say(s=""):
        print(s)
        log.append(s)

    # ---------- 讀資料
    pairs = load_table(args.pairs)
    missing = {args.query_col, args.id_col} - set(pairs.columns)
    if missing:
        raise SystemExit(f"找不到欄位 {missing}，目前欄位：{list(pairs.columns)}。請用 --query-col / --id-col 指定。")
    pairs = pairs.rename(columns={args.query_col: "query", args.id_col: "app_id"})
    pairs["app_id"] = pd.to_numeric(pairs["app_id"], errors="coerce").astype("Int64")
    games = pd.read_parquet(args.games, columns=["app_id", "genres"])
    say("# 訓練／驗證集切分報告")
    say(f"\n原始配對：{len(pairs):,} 筆，涵蓋 {pairs.app_id.nunique():,} 款遊戲")

    # ---------- 基本清理
    n0 = len(pairs)
    pairs = pairs.dropna(subset=["query", "app_id"])
    pairs = pairs[pairs["query"].astype(str).str.strip() != ""]
    bad_id = ~pairs.app_id.isin(games.app_id)
    say(f"\n## 基本檢查")
    say(f"- 缺查詢或缺 app_id：{n0 - len(pairs):,} 筆（移除）")
    say(f"- (d) app_id 不在清洗後資料中：{bad_id.sum():,} 筆（移除）")
    pairs = pairs[~bad_id]
    pairs["_norm"] = pairs["query"].map(norm)
    dup = pairs.duplicated(subset=["_norm", "app_id"])
    say(f"- 完全重複的（查詢, 遊戲）配對：{dup.sum():,} 筆（移除）")
    pairs = pairs[~dup]

    # ---------- (c) 與評估查詢太像 → 從訓練資料移除
    if args.eval_queries:
        ev = load_table(args.eval_queries)
        qcol = args.query_col if args.query_col in ev.columns else ev.columns[0]
        eval_qs = ev[qcol].dropna().astype(str).tolist()
        eval_tok = [tokens(q) for q in eval_qs]
        eval_norm = {norm(q) for q in eval_qs}
        best = []
        for q in pairs["query"]:
            t = tokens(q)
            scores = [jaccard(t, e) for e in eval_tok]
            i = max(range(len(scores)), key=scores.__getitem__) if scores else 0
            best.append((max(scores) if scores else 0.0, eval_qs[i] if eval_qs else ""))
        pairs["_eval_sim"] = [b[0] for b in best]
        pairs["_eval_match"] = [b[1] for b in best]
        leak = (pairs["_eval_sim"] >= args.sim_threshold) | pairs["_norm"].isin(eval_norm)
        say(f"\n## (c) 與評估查詢重疊（F 的 {len(eval_qs)} 句）")
        say(f"- 字詞重疊 ≥ {args.sim_threshold} 或完全相同：{leak.sum():,} 筆（從訓練資料移除）")
        if leak.any():
            say("- 例子：")
            for _, r in pairs[leak].nlargest(5, "_eval_sim").iterrows():
                say(f"  - 訓練：「{r['query']}」\n    評估：「{r['_eval_match']}」（重疊 {r['_eval_sim']:.2f}）")
        pairs[leak].drop(columns=["_norm"]).to_csv(
            os.path.join(args.outdir, "removed_eval_overlap.csv"), index=False, encoding="utf-8-sig")
        pairs = pairs[~leak].drop(columns=["_eval_sim", "_eval_match"])
    else:
        say("\n## (c) 與評估查詢重疊")
        say("- ⚠ 沒有提供 --eval-queries，未檢查。請向 F 拿凍結的評估查詢集後重跑。")

    # ---------- 1. 依遊戲分層切分
    g = games.set_index("app_id")["genres"]
    main_genre = (pairs[["app_id"]].drop_duplicates()
                  .assign(genre=lambda d: d.app_id.map(lambda a: next(
                      (x for x in g.get(a, []) if x not in ("Indie", "Free To Play", "Early Access")),
                      g.get(a, ["Other"])[0] if len(g.get(a, [])) else "Other"))))
    val_ids = (main_genre.groupby("genre", group_keys=False)
               .apply(lambda d: d.sample(frac=args.val_ratio, random_state=args.seed)
                      if len(d) >= 1 / args.val_ratio else d.iloc[0:0])["app_id"])
    pairs["split"] = pairs.app_id.isin(set(val_ids)).map({True: "val", False: "train"})
    train = pairs[pairs.split == "train"].drop(columns=["_norm", "split"])
    val = pairs[pairs.split == "val"].drop(columns=["_norm", "split"])

    # ---------- 2. 洩漏檢查
    shared_games = set(train.app_id) & set(val.app_id)
    shared_q = set(train["query"].map(norm)) & set(val["query"].map(norm))
    say("\n## 切分結果（依遊戲切分、依主要 genre 分層）")
    say(f"- train：{len(train):,} 筆配對，{train.app_id.nunique():,} 款遊戲")
    say(f"- val：{len(val):,} 筆配對，{val.app_id.nunique():,} 款遊戲（{len(val) / max(len(pairs), 1):.1%}）")
    say("\n## 資料洩漏檢查")
    say(f"- (a) 同一款遊戲同時在 train 和 val：{len(shared_games)} 款 {'✅' if not shared_games else '❌'}")
    say(f"- (b) 同一句查詢同時在 train 和 val：{len(shared_q)} 句 "
        f"{'✅' if not shared_q else '⚠（不同遊戲用到同一句泛用查詢，可接受但建議請 D 改寫）'}")
    for q in list(shared_q)[:5]:
        say(f"  - 「{q}」")

    gdist = (main_genre.assign(split=main_genre.app_id.isin(set(val_ids)).map({True: "val", False: "train"}))
             .groupby(["genre", "split"]).size().unstack(fill_value=0))
    gdist = (gdist / gdist.sum() * 100).round(1).sort_values("train", ascending=False).head(10)
    say("\n## 主要 genre 比例（%）：train 與 val 應接近")
    say(gdist.to_string())

    train.to_csv(os.path.join(args.outdir, "train.csv"), index=False, encoding="utf-8-sig")
    val.to_csv(os.path.join(args.outdir, "val.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(args.outdir, "split_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    say(f"\n已輸出：{args.outdir}/train.csv、val.csv、split_report.md")


if __name__ == "__main__":
    main()
