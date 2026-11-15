"""
Steam 語意檢索系統 — A（資料工程）EDA 腳本

讀取清洗後的 data/games_clean.parquet，產生報告用的圖表與統計摘要。

輸出（預設在 preprocessing/eda/）：
  figs/*.png      10 張圖表
  eda_summary.md  統計表＋圖表＋觀察，可直接整理進報告「資料與前處理」章節

用法（在 repo 最外層執行）：
  pip install pandas pyarrow matplotlib
  python preprocessing/eda.py
  # 想一起分析「原始資料」的缺漏比例（多花約 3 分鐘）：
  python preprocessing/eda.py --raw ../games.json
"""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

# 中文字型：Windows 用微軟正黑體，Mac 用蘋方，Linux 用 Noto
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
                                   "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

COLOR = "#4C72B0"
ACCENT = "#DD8452"


# ---------------------------------------------------------------- 工具
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def barh(series, title, xlabel, path, color=COLOR, fmt="{:,.0f}"):
    """水平長條圖，數值最大的在最上面。"""
    s = series[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(s) + 1)))
    bars = ax.barh(s.index.astype(str), s.values, color=color)
    ax.bar_label(bars, labels=[fmt.format(v) for v in s.values], padding=3, fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.12)
    save(fig, path)


def md_table(df, floatfmt="{:,.1f}"):
    """DataFrame → Markdown 表格（不需要額外套件）。"""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            elif isinstance(v, int):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_cleaning_report(path):
    """從 preprocess.py 產生的 eda_report.txt 讀出清洗漏斗的數字。"""
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8").read()
    num = lambda s: int(s.replace(",", ""))
    raw = re.search(r"原始筆數:\s*([\d,]+)", text)
    final = re.search(r"最終筆數:\s*([\d,]+)", text)
    drops = re.findall(r"去除\s*(\S+):\s*([\d,]+)", text)
    if not (raw and final):
        return None
    return {"raw": num(raw.group(1)), "final": num(final.group(1)),
            "drops": [(k, num(v)) for k, v in drops]}


def raw_missing(path):
    """串流讀原始 games.json，計算各欄位在清洗前的缺漏比例。"""
    import ijson

    fields = ["name", "short_description", "detailed_description", "tags", "genres",
              "categories", "supported_languages", "header_image", "release_date",
              "developers", "publishers"]
    empty = {f: 0 for f in fields}
    n = 0
    price_zero = 0
    with open(path, "rb") as fh:
        for _, g in ijson.kvitems(fh, ""):
            n += 1
            for f in fields:
                v = g.get(f)
                if v is None or (hasattr(v, "__len__") and len(v) == 0):
                    empty[f] += 1
            if not g.get("price"):
                price_zero += 1
    rows = [{"欄位": f, "缺漏筆數": empty[f], "缺漏比例 (%)": empty[f] / n * 100} for f in fields]
    rows.append({"欄位": "price（為 0）", "缺漏筆數": price_zero, "缺漏比例 (%)": price_zero / n * 100})
    return n, pd.DataFrame(rows).sort_values("缺漏比例 (%)", ascending=False)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games_clean.parquet")
    ap.add_argument("--report", default="data/eda_report.txt", help="preprocess.py 產生的清洗統計")
    ap.add_argument("--raw", default=None, help="（選用）原始 games.json，分析清洗前的缺漏")
    ap.add_argument("--outdir", default="preprocessing/eda")
    args = ap.parse_args()

    figdir = os.path.join(args.outdir, "figs")
    os.makedirs(figdir, exist_ok=True)
    df = pd.read_parquet(args.data)
    N = len(df)
    md = ["# EDA：清洗後的 Steam 遊戲資料", "",
          f"資料：`{args.data}`，共 **{N:,}** 款遊戲。本檔由 `preprocessing/eda.py` 自動產生。", ""]
    findings = []

    # ---- 1. 清洗漏斗
    rep = parse_cleaning_report(args.report)
    if rep:
        steps = pd.Series(dict(rep["drops"]))
        barh(steps.sort_values(ascending=False), "清洗時各步驟去除的筆數", "筆數",
             os.path.join(figdir, "01_cleaning_drops.png"), color=ACCENT)
        funnel = pd.DataFrame(
            [{"步驟": "原始資料", "筆數": rep["raw"]}]
            + [{"步驟": f"去除：{k}", "筆數": -v} for k, v in rep["drops"]]
            + [{"步驟": "**清洗後**", "筆數": rep["final"]}])
        md += ["## 1. 清洗流程", "", md_table(funnel), "",
               f"保留比例：**{rep['final'] / rep['raw']:.1%}**", "",
               "![清洗各步驟去除筆數](figs/01_cleaning_drops.png)", ""]
        biggest = max(rep["drops"], key=lambda kv: kv[1])
        findings.append(f"清洗後保留 {rep['final']:,} / {rep['raw']:,} 筆（{rep['final'] / rep['raw']:.1%}），"
                        f"去除最多的是「{biggest[0]}」（{biggest[1]:,} 筆）。")

    # ---- 2. 原始資料缺漏（選用）
    if args.raw:
        print("分析原始資料缺漏中（約 3 分鐘）…")
        n_raw, miss = raw_missing(args.raw)
        barh(miss.set_index("欄位")["缺漏比例 (%)"], f"原始資料各欄位缺漏比例（{n_raw:,} 筆）", "缺漏比例 (%)",
             os.path.join(figdir, "02_raw_missing.png"), color=ACCENT, fmt="{:.1f}%")
        md += ["## 2. 原始資料缺漏（清洗前）", "", md_table(miss), "",
               "![原始資料缺漏比例](figs/02_raw_missing.png)", ""]

    # ---- 3. 清洗後欄位覆蓋率
    cover = pd.DataFrame([
        ("有 tags", (df.tags.str.len() > 0).mean()),
        ("有 genres", (df.genres.str.len() > 0).mean()),
        ("有 categories", (df.categories.str.len() > 0).mean()),
        ("有封面圖 header_image", (df.header_image.str.len() > 0).mean()),
        ("有發行年份", df.release_year.notna().mean()),
    ], columns=["欄位", "比例"])
    cover["比例 (%)"] = cover.pop("比例") * 100
    barh(cover.set_index("欄位")["比例 (%)"].sort_values(ascending=False), "清洗後各欄位有值的比例",
         "比例 (%)", os.path.join(figdir, "03_field_coverage.png"), fmt="{:.1f}%")
    md += ["## 3. 清洗後欄位覆蓋率", "", md_table(cover), "",
           "![欄位覆蓋率](figs/03_field_coverage.png)", ""]

    # ---- 4. 每款遊戲的 tag 數
    ntags = df.tags.str.len()
    dist = ntags.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(dist.index.astype(str), dist.values, color=[ACCENT if i == 0 else COLOR for i in dist.index])
    ax.bar_label(bars, labels=[f"{v / N:.1%}" for v in dist.values], fontsize=7, padding=2)
    ax.set_title("每款遊戲的 tag 數量（清洗時最多保留 10 個）")
    ax.set_xlabel("tag 數")
    ax.set_ylabel("遊戲數")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, os.path.join(figdir, "04_tags_per_game.png"))
    no_tag = (ntags == 0).mean()
    md += ["## 4. 標籤完整度", "",
           f"- 沒有任何 tag：**{no_tag:.1%}**（{(ntags == 0).sum():,} 款）",
           f"- 剛好 10 個 tag（達上限）：{(ntags == 10).mean():.1%}",
           f"- 平均 tag 數：{ntags.mean():.2f}", "",
           "![每款遊戲 tag 數](figs/04_tags_per_game.png)", ""]
    findings.append(f"{no_tag:.1%} 的遊戲沒有任何 tag，只靠標籤檢索會找不到這些遊戲，"
                    "因此 doc_text 合併了 genres、categories 與簡介。")

    # ---- 5. 新遊戲比較缺 tag？（依發行年份）
    by_year = (df.dropna(subset=["release_year"])
                 .assign(no_tag=ntags == 0)
                 .groupby("release_year")
                 .agg(遊戲數=("app_id", "size"), 無tag比例=("no_tag", "mean")))
    by_year = by_year[(by_year.index >= 2006) & (by_year["遊戲數"] >= 100)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(by_year.index, by_year["無tag比例"] * 100, marker="o", color=ACCENT)
    ax.set_title("各發行年份「沒有任何 tag」的遊戲比例")
    ax.set_xlabel("發行年份")
    ax.set_ylabel("無 tag 比例 (%)")
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, os.path.join(figdir, "05_no_tag_by_year.png"))
    latest = int(by_year.index.max())
    latest_rate = by_year.loc[latest, "無tag比例"]
    older = by_year[by_year.index <= 2015]["無tag比例"].mean()
    reviews = df.positive + df.negative
    med_no, med_yes = reviews[ntags == 0].median(), reviews[ntags > 0].median()
    tbl = by_year.reset_index().rename(columns={"release_year": "年份"})
    tbl["年份"] = tbl["年份"].astype(int).astype(str)
    tbl["無tag比例 (%)"] = tbl.pop("無tag比例") * 100
    md += ["## 5. 新遊戲的標籤缺漏", "",
           "![各年份無 tag 比例](figs/05_no_tag_by_year.png)", "",
           f"- 2015 年以前發行的遊戲，平均只有 {older:.1%} 沒有 tag；{latest} 年發行的遊戲則是 {latest_rate:.1%}。",
           f"- 沒有 tag 的遊戲，評價數（正評＋負評）中位數為 {med_no:,.0f}；有 tag 的為 {med_yes:,.0f}。",
           "- Steam 的 tag 由玩家投票產生，新遊戲或玩家少的遊戲還沒累積到標籤；"
           f"{latest} 年幾乎全部沒有 tag，也可能是資料集收集標籤的時間落後於遊戲上架。"
           "無論原因為何，在本資料中只靠 tag 檢索都找不到這些遊戲。", "",
           "<details><summary>各年份數據</summary>", "", md_table(tbl), "", "</details>", ""]
    findings.append(f"沒有 tag 的遊戲集中在新遊戲與冷門遊戲：2015 年以前僅 {older:.1%} 無 tag，"
                    f"{latest} 年發行的則為 {latest_rate:.1%}；無 tag 遊戲的評價數中位數只有 {med_no:,.0f}"
                    f"（有 tag 者為 {med_yes:,.0f}）。這與企劃書指出的「新遊戲、小遊戲難以被發現」一致。")

    # ---- 6. doc_text 長度
    wlen = df.doc_text.str.split().str.len()
    dlen = df.short_description.str.split().str.len()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(wlen, bins=60, color=COLOR, alpha=0.85, label="doc_text")
    ax.hist(dlen, bins=60, color=ACCENT, alpha=0.6, label="short_description")
    ax.axvline(192, color="red", ls="--", lw=1)
    ax.text(192, ax.get_ylim()[1] * 0.9, " ≈256 tokens\n（MiniLM 上限）", color="red", fontsize=8, va="top")
    ax.set_title("文本長度分布（以空白分詞的字數）")
    ax.set_xlabel("字數")
    ax.set_ylabel("遊戲數")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, os.path.join(figdir, "06_text_length.png"))
    stats = pd.DataFrame({"doc_text": wlen.describe(), "short_description": dlen.describe()}).T
    stats = stats.rename(columns={"count": "筆數", "mean": "平均", "std": "標準差", "min": "最短",
                                  "25%": "Q1", "50%": "中位數", "75%": "Q3", "max": "最長"})
    stats.insert(0, "欄位", stats.index)
    md += ["## 6. 文本長度", "", md_table(stats.reset_index(drop=True)), "",
           "![文本長度分布](figs/06_text_length.png)", ""]
    findings.append(f"doc_text 平均 {wlen.mean():.1f} 字、最長 {wlen.max()} 字，"
                    f"{(wlen > 192).mean():.1%} 超過約 256 tokens，MiniLM 編碼時幾乎不會被截斷。")

    # ---- 7. Genres / Tags
    genres = df.explode("genres")["genres"].dropna().value_counts()
    tags = df.explode("tags")["tags"].dropna().value_counts()
    barh(genres.head(15), "最常見的 15 個 Genres", "遊戲數", os.path.join(figdir, "07_top_genres.png"))
    barh(tags.head(20), "最常見的 20 個 Tags", "遊戲數", os.path.join(figdir, "08_top_tags.png"))
    md += ["## 7. 類型與標籤", "",
           f"共 {len(genres)} 種 genre、{len(tags):,} 種 tag。", "",
           "![Top genres](figs/07_top_genres.png)", "", "![Top tags](figs/08_top_tags.png)", ""]
    findings.append(f"Indie 占 {genres.get('Indie', 0) / N:.1%}，類型分布高度不平均，"
                    "抽樣訓練資料時應依 genre 分層，避免被 Indie 主導。")

    # ---- 8. 發行年份
    yr = df.release_year.dropna().astype(int).value_counts().sort_index()
    yr = yr[yr.index >= 2000]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(yr.index, yr.values, color=COLOR)
    ax.set_title("各年份發行的遊戲數")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("發行年份")
    ax.set_ylabel("遊戲數")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, os.path.join(figdir, "09_release_year.png"))
    since2020 = (df.release_year >= 2020).mean()
    md += ["## 8. 發行年份", "", f"2020 年以後發行的遊戲占 **{since2020:.1%}**。", "",
           "![發行年份](figs/09_release_year.png)", ""]

    # ---- 9. 價格與篩選欄位
    bins = [-0.01, 0, 4.99, 9.99, 19.99, 39.99, 1e9]
    labels = ["免費", "$0.01–4.99", "$5–9.99", "$10–19.99", "$20–39.99", "$40 以上"]
    price = pd.cut(df.price, bins=bins, labels=labels).value_counts().reindex(labels)
    flags = pd.Series({"免費 is_free": df.is_free.mean() * 100,
                       "多人 is_multiplayer": df.is_multiplayer.mean() * 100,
                       "成人 is_adult": df.is_adult.mean() * 100})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    b = a1.bar(price.index, price.values, color=COLOR)
    a1.bar_label(b, labels=[f"{v / N:.1%}" for v in price.values], fontsize=8, padding=2)
    a1.set_title("價格分布")
    a1.set_ylabel("遊戲數")
    a1.tick_params(axis="x", labelsize=8)
    b = a2.bar(flags.index, flags.values, color=ACCENT)
    a2.bar_label(b, labels=[f"{v:.1f}%" for v in flags.values], fontsize=8, padding=2)
    a2.set_title("篩選欄位為 True 的比例")
    a2.set_ylabel("%")
    a2.tick_params(axis="x", labelsize=8)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    save(fig, os.path.join(figdir, "10_price_and_flags.png"))
    ptbl = pd.DataFrame({"價格區間": labels, "遊戲數": price.values.astype(int),
                         "比例 (%)": price.values / N * 100})
    md += ["## 9. 價格與篩選欄位", "", md_table(ptbl), "",
           f"- 免費：{df.is_free.mean():.1%}　多人：{df.is_multiplayer.mean():.1%}　成人：{df.is_adult.mean():.1%}",
           f"- 付費遊戲價格中位數：${df.loc[df.price > 0, 'price'].median():.2f}", "",
           "![價格與篩選欄位](figs/10_price_and_flags.png)", ""]

    # ---- 主要觀察
    md += ["## 主要觀察", ""] + [f"{i}. {f}" for i, f in enumerate(findings, 1)] + [""]
    with open(os.path.join(args.outdir, "eda_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    print("\n".join(["主要觀察："] + [f"  {i}. {f}" for i, f in enumerate(findings, 1)]))
    print(f"\n已輸出：{args.outdir}/eda_summary.md 與 {figdir}/ 底下的圖表")


if __name__ == "__main__":
    main()
