# 資料前處理（負責人：A）

本資料夾負責把 Kaggle 的 Steam 原始資料清洗成 BM25、SBERT、微調、前端共用的 `data/games_clean.parquet`（放在 repo 最外層的 `data/`）。

## 資料來源

- 來源：Kaggle — [Steam Games Dataset (fronkongames)](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)
- 使用檔案：`games.json`（約 2026/11/02 更新的版本，2026/11/05 下載；Kaggle 頁面當時顯示「3 天前更新」）
- 原始筆數：**147,352**
- 注意：資料集附的 `games.csv` 只有 125,865 筆，是較舊的快照（企劃書的「約 12 萬筆」即來自此檔）。本專案改用較新、欄位較完整的 `games.json`（tags 附玩家投票數）。

## 如何重現

在 repo 最外層執行：

```bash
pip install pandas pyarrow langdetect tqdm ijson
python preprocessing/preprocess.py --input <games.json 的路徑> --outdir data/
```

- `games.json` 約 1 GB，未放進 repo（已列入 `.gitignore`），請自行從 Kaggle 下載。
- 資料已是最終版，**組員不需要重跑**，直接讀 `data/games_clean.parquet` 即可。
- `preprocessing/to_excel.py` 可把資料轉成 Excel 方便檢視（同樣在 repo 最外層執行；輸出的 .xlsx 不上傳）。
- 腳本以 ijson 串流讀取，不會把整個檔案載入記憶體。
- langdetect 已固定 seed，同一份 `games.json` 每次跑出來結果相同。

## 清洗方法

每款遊戲依序經過以下檢查，任一項不通過就整筆去除：

| 步驟 | 規則 | 理由 |
|---|---|---|
| 1. 文字清理 | 去除 HTML 標籤、HTML entity（`&amp;`→`&`）、網址、控制字元；NFKC 正規化；合併多餘空白 | 原始簡介含 HTML，會干擾斷詞與編碼 |
| 2. 缺名稱 | 清理後 `name` 為空 | 無法顯示與辨識 |
| 3. 缺簡介／過短 | `short_description` 少於 5 個字 | 文字太少，無法做語意檢索 |
| 4. 不支援英文 | `supported_languages` 不含 English | 查詢與模型（MiniLM）皆為英文 |
| 5. 簡介非英文 | 英文字母比例 < 90%，或 langdetect 判定非 `en` | 有些遊戲支援英文但簡介是其他語言 |
| 6. 非遊戲軟體 | genres 扣掉 Free To Play / Early Access 後，**全部**屬於軟體／影片類別（Utilities、Design & Illustration、Animation & Modeling、Video Production、Audio Production、Photo Editing、Education、Game Development、Movie、Documentary 等） | 避免搜尋遊戲時出現繪圖軟體、工具程式。只要含一個遊戲類別（如 Education + Puzzle）就保留 |
| 7. 去除重複 | `name` 與 `short_description` 皆相同者，只保留評價數（positive+negative）最多的一筆 | 同一款遊戲重複上架 |

> 「去除非英文」是**整筆遊戲去除**，不是刪除非英文字元。

通過檢查的遊戲另外做以下處理：

- **tags**：依玩家投票數由高到低，只保留前 10 個（後段標籤多為雜訊）。
- **doc_text**：組成檢索用的結構化文本。順序是 `Title → Genres → Tags → Description → Features(categories)`，把重要資訊放前面，避免超過 MiniLM 256 tokens 上限時被截斷。
  - 範例：`Title: Relax Garden. Genres: Casual, Indie. Tags: Relaxing, Cute. Description: A cozy & relaxing gardening game with beautiful hand-drawn art. Features: Single-player.`
- **篩選欄位**：`is_free`（價格為 0）、`is_multiplayer`（categories 含 Multi-player、Co-op、Online PvP 等）、`is_adult`（required_age ≥ 18，或 tags 含 Sexual Content / Nudity 等）。

## 輸出檔案

| 檔案 | 說明 | 是否在 repo |
|---|---|---|
| `data/games_clean.parquet` | 完整清洗資料（130,020 筆，約 55 MB，最終版不再更新） | 是 |
| `data/games_clean_sample.parquet` | 隨機 2,000 筆（random_state=42），開發測試用 | 是 |
| `data/eda_report.txt` | 清洗統計與 EDA，由腳本自動產生 | 是 |

### 欄位

| 欄位 | 型態 | 說明 | 主要使用者 |
|---|---|---|---|
| `app_id` | int | Steam App ID，**全組共用的遊戲 ID** | 全組 |
| `doc_text` | str | 檢索用結構化文本，**BM25 與 SBERT 都用這欄** | B、C、D |
| `name` | str | 遊戲名稱 | E |
| `short_description` | str | 清理後的簡介 | D、E |
| `tags` | list[str] | 前 10 個標籤 | D |
| `genres` | list[str] | 類型 | D |
| `categories` | list[str] | 功能類別（Single-player、Co-op…） | D |
| `price` | float | 價格（美元） | E |
| `is_free` / `is_multiplayer` / `is_adult` | bool | 篩選用 | E |
| `required_age` | int | 年齡限制 | E |
| `release_date` / `release_year` | str / int | 發行日期 | E |
| `header_image` | str | 封面圖網址 | E |
| `store_url` | str | Steam 商店連結 | E |
| `positive` / `negative` | int | 正評／負評數 | E |

### 全組約定

1. **用 `app_id` 當遊戲 ID**。parquet 裡是整數；依 `api.py` 的介面約定，retriever 回傳的 `game_id` 是**字串** `str(app_id)`。B、C 的結果才能合併成候選池，G 才能算指標。
2. **不要自行重新排序或篩選後再建索引**。FAISS 的第 i 個向量 = parquet 的第 i 筆。
3. BM25 的斷詞由 B 自行處理；SBERT 直接吃完整的 `doc_text`，**不要斷詞**。

```python
import pandas as pd
df = pd.read_parquet("data/games_clean.parquet")   # 需 pip install pyarrow
ids   = df["app_id"].astype(str).tolist()   # 第 i 筆 = 第 i 個向量；API 的 game_id 用字串
texts = df["doc_text"].tolist()
```

## 清洗結果

> 以下為加入「非遊戲軟體」過濾後的正式版本。完整統計見 `data/eda_report.txt`。

| 項目 | 筆數 |
|---|---|
| 原始筆數 | 147,352 |
| 去除：缺名稱 | 1 |
| 去除：缺簡介／過短 | 10,970 |
| 去除：不支援英文 | 4,426 |
| 去除：簡介非英文 | 374 |
| 去除：非遊戲軟體 | 1,446 |
| 去除：重複 | 115 |
| **最終筆數** | **130,020**（保留 88.2%） |

### 觀察

- `doc_text` 平均 61.2 字、最短 14 字、最長 144 字，全部在 MiniLM 256 tokens 上限內，不會被截斷。
- **39.8% 的遊戲沒有任何 tag**，證實企劃書所說的「小遊戲標籤不完整」。這也是把 genres、categories 和簡介併入 `doc_text` 的原因：只靠 tag，這些遊戲搜不到。
- 免費遊戲 14.1%，多人遊戲 18.4%，成人內容 2.1%。
- 「簡介非英文」只去除 374 筆，因為大部分非英文遊戲在「不支援英文」那一步就被擋掉了。
- 過濾後仍有 230 款遊戲帶 Utilities 類別，這些同時有遊戲類別（例如 Utilities + Simulation），依規則保留。
- 最常見的 genres 依序為 Indie（93,717）、Casual（59,073）、Action（52,669）、Adventure（49,698）、Simulation（29,074）。

## EDA（探索性資料分析）

```bash
pip install matplotlib
python preprocessing/eda.py                      # 約 30 秒
python preprocessing/eda.py --raw ../games.json  # 加上「原始資料缺漏」分析，多約 3 分鐘
```

輸出到 `preprocessing/eda/`：`eda_summary.md`（統計表＋圖表＋主要觀察）與 `figs/` 底下的圖表，可直接用在報告的「資料與前處理」章節。

## 與 API 的串接（api.py 的 TODO(A)，已完成）

- `api.py` 啟動時讀取一次 `data/games_clean.parquet`，以 `app_id` 建索引，`get_game_metadata()` 從這裡回傳名稱、簡介、封面圖。
- `GET /health` 會顯示 `"mode": "data"` 和 `"games_loaded": 130020`；找不到 parquet 時退回假資料（`"mode": "mock"`）。
- 目前 B、C 的 retriever 還是假的，假資料 ID `1002` 剛好是真實遊戲 Rag Doll Kung Fu，所以 demo 時會出現這款遊戲。換成真的 retriever 並刪除 `MOCK_GAMES` 後就不會了。
- 載入時另外讀了 `price`、`is_free`、`is_multiplayer`，給 E 之後做篩選用。
