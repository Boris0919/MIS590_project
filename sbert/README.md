# 向量模型與索引（負責人：C）

本資料夾（`sbert/`）負責 SBERT 語意檢索：把遊戲的 `doc_text` 編碼成向量，建立 FAISS `IndexFlatIP` 索引，並提供與 `api.py` 相同介面的 retriever，讓使用者輸入自然語言查詢後找出語意最相近的遊戲。

有兩組模型與索引，介面完全相同：

| API 的 `model` | 模型 | 模型資料夾 | 索引資料夾 |
|---|---|---|---|
| `sbert` | 未微調 `sentence-transformers/all-MiniLM-L6-v2`（自動從 Hugging Face 下載） | 不需要 | `data/index/sbert/` |
| `sbert_ft` | D 微調後的模型 `minilm-steam-v1` | `models/minilm-steam-v1/` | `data/index/sbert_ft/` |

## 檔案一覽

| 檔案 | 說明 | 是否在 repo |
|---|---|---|
| `sbert/sbert_retriever.py` | 建索引函式 `build_index` 與檢索類別 `SbertRetriever`，介面與 `api.py` 的 retriever 相同 | 是 |
| `sbert/notebooks/W4_C_MiniLM_FAISS_finetuned_colab.ipynb` | Colab notebook（未微調、微調通用，只改「設定」那一格）：全量編碼、建 `IndexFlatIP`、驗證對齊、量測延遲與記憶體、存檔、測試 retriever | 是 |
| `models/minilm-steam-v1/` | D 微調後的模型資料夾（約 87 MB） | 否（放 Drive，見下方） |
| `games.faiss` | FAISS `IndexFlatIP` 索引（向量搜尋用） | 否（太大，見下方） |
| `app_ids.npy` | 索引位置 → `app_id` 的對照表 | 否（與 `games.faiss` 成組，一起放 Drive） |
| `emb.npy` | 所有遊戲的原始向量（`float32`） | 否（太大，見下方） |
| `index_info.json` | 索引的說明（使用的模型、是否微調、筆數、維度、建立時間） | 否（跟索引一起放 Drive） |

## 整體流程

```
【建索引（離線，每個模型各做一次）】
games_clean.parquet 的 doc_text ──► 模型編碼 ──► emb.npy
                                                └─► games.faiss
games_clean.parquet 的 app_id   ─────────────────► app_ids.npy

【查詢（線上，每次請求）】
使用者查詢 ──► 同一個模型編碼 ──► games.faiss 搜尋 ──► 位置編號
                                                    └─► app_ids.npy 查表 ──► game_id（字串）
```

遊戲名稱、簡介、封面圖等文字資料**不在**索引檔裡，仍由 `api.py` 讀取 `data/games_clean.parquet` 取得。

## 索引檔內容

三個檔案**必須成組使用**（同一個模型、同一份資料、同一個順序）。未微調與微調各一組，格式相同。

| 檔案 | 內容 | 形狀／型態 | 大小（130,020 筆） |
|---|---|---|---|
| `emb.npy` | 第 i 列 = 第 i 款遊戲 `doc_text` 的向量，已 L2 正規化（長度 1） | `(N, 384)`，`float32` | 約 190 MiB |
| `games.faiss` | `IndexFlatIP`（暴力搜尋、內積）；內含與 `emb.npy` 相同的向量，只回傳位置編號與分數 | N 個 384 維向量 | 約 190 MiB |
| `app_ids.npy` | 第 i 個值 = parquet 第 i 筆的 `app_id` | `(N,)`，整數 | 約 1 MB |

- 向量已正規化，所以**內積 = cosine 相似度**，分數越大越相似（約 0–1）。
- FAISS 只回傳「第幾筆」，要靠 `app_ids.npy` 才知道是哪款遊戲。
- 線上查詢只會讀 `games.faiss` 和 `app_ids.npy`；`emb.npy` 是保留備用（換索引類型或做分析時，不必重新編碼）。

快速確認三個檔案一致：

```python
import numpy as np, faiss
emb = np.load("emb.npy");     print(emb.shape, emb.dtype)
ids = np.load("app_ids.npy"); print(ids.shape, ids[:5])
idx = faiss.read_index("games.faiss"); print(idx.ntotal, idx.d)
print(np.allclose(idx.reconstruct(0), emb[0]))   # True
```

## 微調模型（D）

模型資料夾 `minilm-steam-v1` 是 D 以 `all-MiniLM-L6-v2` 微調的 SentenceTransformer（資訊來自 D 的模型說明）：

- 輸出 384 維、`max_seq_length` = 256，結構為 Transformer → Pooling（mean）→ Normalize。
- 訓練資料：7,462 筆「查詢 → `doc_text`」配對；損失函數 `MultipleNegativesRankingLoss`；2 個 epoch、batch size 64、學習率 2e-5。
- D 自己的驗證集 `ndcg@10` 由 0.4152 提升到 0.8289。**這是 D 的驗證結果，不是最終成績**；正式比較以 G 使用 F 的評估查詢與標註算出的指標為準。
- 資料夾內容（`modules.json` 必須在最上層）：`modules.json`、`config.json`、`config_sentence_transformers.json`、`sentence_bert_config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`1_Pooling/`、`2_Normalize/`（另有 `train_report.json` 與模型說明）。**子資料夾一個都不能少**，否則模型載不起來。
- 模型是用 Sentence Transformers 6.3.0／Transformers 5.22.1 存的。**舊版載不了**：Colab 預設的 sentence-transformers 5.7.0 就無法載入，必須先 `pip install -U sentence-transformers`（notebook 第 1 格已加入；`Requirements.txt` 請寫 `sentence-transformers>=6.3.0`）。

## 如何使用

以下指令都在 repo 最外層執行。

### 1. 取得模型與索引檔（建議，不需要自己重建）

所有檔案放在 Google Drive (連結：`https://drive.google.com/drive/folders/1VnsrtNuqmwROia1v0TIh2V9ttl80GOZb?usp=drive_link`)，**不進 git**：

| 要放的位置 | Drive 來源 | 說明 |
|---|---|---|
| `data/index/sbert/`，例如 `C:\MIS590_project-main/data/index/sbert/` | Drive 的 `IR_steam/index/sbert` | 未微調索引，內有四個檔案；直接下載 index 資料夾放進專案的 data 資料夾內就好，**資料夾名稱不用再改** |
| `data/index/sbert_ft/`，例如 `C:\MIS590_project-main/data/index/sbert_ft/` | Drive 的 `IR_steam/index/sbert_ft` | 微調索引，內有四個檔案；index 資料夾內就有 sbert 和 sbert_ft 資料夾了 |
| `models/minilm-steam-v1/`，例如 `C:\MIS590_project-main/models/minilm-steam-v1/` | Drive 的 `IR_steam/models/minilm-steam-v1` | D 的模型；**整個資料夾(models)下載後，資料夾名稱不用改**，`modules.json` 要在 `models/minilm-steam-v1/` 這一層 |

注意：
- `data/index/` 與 `models/` 都已列入 `.gitignore`，不會被誤傳。
- Windows 的 faiss 讀不了路徑裡有中文等非英文字元的索引檔，請把專案放在英文路徑（例如 `C:\MIS590_project-main`）。
- 只裝其中一組也能運作：沒有微調模型與索引時，`sbert_ft` 自動等同 `sbert`；兩樣缺一樣，啟動訊息會寫出缺哪一個。

### 2. 或自行重建索引（一般組員不需要）

只需要 `sbert/sbert_retriever.py` 和 `data/games_clean.parquet`，**不需要 notebook**。需先 `pip install faiss-cpu sentence-transformers pandas pyarrow`。指令寫成單行，Windows 的 cmd、PowerShell 與 macOS、Linux 都能用：

```bash
# 未微調
python sbert/sbert_retriever.py --parquet data/games_clean.parquet --model sentence-transformers/all-MiniLM-L6-v2 --out data/index/sbert

# 微調（模型資料夾需先放好）
python sbert/sbert_retriever.py --parquet data/games_clean.parquet --model models/minilm-steam-v1 --out data/index/sbert_ft
```

會讀取 `app_id` 與 `doc_text`，編碼後在 `--out` 資料夾產生 `games.faiss`、`app_ids.npy`、`emb.npy`、`index_info.json`。全量資料在有 GPU 的機器上約需 3 分鐘（Colab T4 實測，未微調），沒有 GPU 會慢很多。

想要額外的驗證（對齊檢查、模型與索引配對檢查、延遲量測、存到 Drive），請改用 `sbert/notebooks/W4_C_MiniLM_FAISS_finetuned_colab.ipynb`（建議在 Colab 執行）。

### 3. 查詢

```python
from sbert.sbert_retriever import SbertRetriever

r = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",          # 微調版：models/minilm-steam-v1
                   "data/index/sbert/games.faiss",                    # 微調版：data/index/sbert_ft/games.faiss
                   "data/index/sbert/app_ids.npy")                    # 微調版：data/index/sbert_ft/app_ids.npy
r("relaxing open-world exploration game", 5)
# -> [("123456", 0.62), ("789012", 0.58), ...]   (game_id 字串, 相似度)，由高到低
```

### 4. 在 `api.py` 的載入方式

`api.py` 啟動時各載入一次，路徑與環境變數如下（實際程式見 `api.py`，以它為準）：

| 項目 | 預設位置 | 用環境變數改 |
|---|---|---|
| 未微調索引 | `data/index/sbert/` | `SBERT_INDEX`（或 `STEAM_SBERT_DIR`） |
| 微調模型 | `models/minilm-steam-v1/` | `SBERT_FT_MODEL` |
| 微調索引 | `data/index/sbert_ft/` | `SBERT_FT_INDEX` |

- 找不到索引檔或套件沒裝時，`sbert` 會退回 mock，讓沒有索引檔的組員也能跑 API。
- 啟動訊息會顯示 `[sbert] index ready`、`[sbert_ft] index ready`；缺檔時會寫明缺什麼。`GET /health` 的 `retrievers` 欄位會顯示 `real`、`alias of sbert` 或 `mock`。
- 索引筆數與 `app_ids.npy` 對不上，或索引維度與模型不符，會直接報 `AssertionError`（刻意不退回 mock）。

## 設計與約定

- **文本欄位**：用 `doc_text`（順序 Title → Genres → Tags → Description → Features），與 BM25 相同，比較才公平；微調訓練用的也是這個格式。不斷詞，直接把完整文本交給模型。
- **模型**：384 維，`max_seq_length` = 256 tokens。
- **ID**：parquet 的 `app_id` 是整數，retriever 回傳的 `game_id` 是字串 `str(app_id)`。
- **順序**：不排序、不篩選。FAISS 的第 i 個向量 = parquet 的第 i 筆 = `app_ids.npy` 的第 i 個值。
- **介面**：`retriever(query: str, top_k: int) -> [(game_id: str, score: float)]`，由高到低。分數是 cosine 相似度，與 BM25 分數不能直接比較，UI 以名次比較。
- **價格／多人模式過濾**：由 `api.py` 統一處理，對 BM25、SBERT、SBERT 微調一視同仁，`sbert_retriever.py` 本身不做過濾。請求可帶 `max_price`（美元，免費遊戲價格為 0）、`multiplayer_only`、`free_only`；API 先向 retriever 多取候選，再用 A 資料的 `price`、`is_multiplayer` 篩選並取前 `top_k` 筆，結果與「完整排名篩選後取前 k 筆」完全相同，索引不受影響。
- **模型與索引必須成對**：查詢與文件要用**同一個模型**編碼。微調模型一定要搭配用它重新編碼的 `sbert_ft` 索引，**不可**搭配未微調索引（兩者都是 384 維，維度檢查抓不到，結果會悄悄變錯）。notebook 的最後一格會用 retriever 載入的模型重新編碼幾筆文本，與索引內的向量比對，確認兩者是同一組。

## Notebook 說明（`W4_C_MiniLM_FAISS_finetuned_colab.ipynb`）

執行前先在 Colab 切換到 GPU 執行階段，再**由上往下依序執行**。未微調與微調用同一份，只改「設定」那一格：

| `USE_FINE_TUNED` | 使用的模型 | 輸出到 Drive |
|---|---|---|
| `False`（預設） | `all-MiniLM-L6-v2` | `IR_steam/index/sbert/` |
| `True` | `IR_steam/models/minilm-steam-v1`（整個資料夾要先放進 Drive） | `IR_steam/index/sbert_ft/` |

| Cell | 內容 |
|---|---|
| 1 | 安裝套件（`USE_GPU_FAISS` 開關：預設 `faiss-cpu`，`True` 改裝 `faiss-gpu-cu12`） |
| 2 | 匯入套件、確認 GPU 與版本 |
| 設定 | 選擇未微調或微調、掛載 Google Drive、決定輸出資料夾；微調模式會檢查模型資料夾是否完整 |
| 3 | 讀取 parquet，檢查是否符合全組約定（未重排、`app_id` 不重複、`doc_text` 無空值、筆數 130,020） |
| 4 | 載入模型（微調模式另外確認輸出與原始模型不同）、檢查 `doc_text` 是否超過 256 tokens、編碼成向量 |
| 5 | 建 `IndexFlatIP`、定義 `search`／`search_df`、對齊檢查（隨機 1,000 筆）、四類查詢試搜 |
| 6 | 用真實索引量測記憶體、編碼時間、查詢編碼與 FAISS 搜尋延遲 |
| 7 | 存檔到 Google Drive（`games.faiss`、`emb.npy`、`app_ids.npy`、`index_info.json`）並重新載入驗證 |
| 8 | 用 `sbert_retriever.py` 載入索引，驗證回傳格式、與 notebook 結果一致，並做模型與索引配對檢查 |
| 9（選用） | 微調模式：與未微調索引比較前 10 名重疊數與前 3 名遊戲 |

## 注意事項

- `games.faiss` 與 `emb.npy` 各約 190 MiB，超過 GitHub 單檔 100 MB 上限，**不放進 repo**；模型資料夾也走 Drive。
- 小樣本（2,000 筆）的索引只供測試：它是隨機抽樣，第 i 筆**不等於**完整資料的第 i 筆，不可搭配 `games_clean.parquet` 使用。用小樣本測試 API 時，`STEAM_DATA` 與 `SBERT_INDEX` 要成對設定（都用小樣本，或都用完整）；不成對時 `api.py` 啟動會印出警告。
- 微調模型的路徑、索引資料夾的名稱若與預設不同，請用環境變數 `SBERT_FT_MODEL`、`SBERT_FT_INDEX` 指定。
- `IndexFlatIP` 是暴力搜尋，結果最精確；記憶體約 N × 384 × 4 bytes（130,020 筆約 190 MiB）。同時載入未微調與微調兩組時，索引記憶體約為兩倍。
- 在微調索引與模型都就位之前，`sbert_ft` 會回傳與 `sbert` 相同的結果（`/health` 顯示 `alias of sbert`）。
- 部署的機器可能沒有 GPU，`SbertRetriever` 會自動退回 CPU。

## 微調前後的結果差異（初步觀察，不是評估）

用 proposal 的 4 類範例查詢加 1 個一般查詢，比較未微調與微調索引各自的前 10 名（notebook 的 cell 9）：

| 查詢 | 前 10 名重疊 |
|---|---|
| Relaxing open-world exploration game with beautiful art style and ambient soundtrack | 0／10 |
| Post-apocalyptic survival game featuring base building and deep resource management | 2／10 |
| Story-rich RPG with meaningful moral choices and multiple branching endings | 1／10 |
| Fast-paced sci-fi roguelike deckbuilding game with permadeath | 3／10 |
| multiplayer game for kids | 1／10 |

微調明顯改變了排序（微調與原始模型對同一批文本的向量，餘弦相似度只有約 0.52–0.67）。**這只說明「不一樣」，沒有說明「比較好」**：沒有相關性標註，無法判斷好壞；結論以 G 用 F 的評估查詢與標註算出的 P@K、NDCG@K、MRR 為準。

## 效能數據（Colab 初步量測；W3 G 量測、W6 在展示機器上正式量測後更新）

環境：Colab Tesla T4、130,020 筆、`IndexFlatIP`、未微調 `all-MiniLM-L6-v2`、`batch_size=128`。查詢延遲為 100 次（5 個查詢各 20 次，已熱機）的統計，不含 metadata 查詢與 HTTP。「微調後」欄位為微調版 notebook（2026/11/29，Colab T4）的 cell 6 實測。

| 項目 | 未微調 | 微調後 |
|---|---|---|
| 全量編碼時間 | 3.0 分鐘（177.7 秒，731 筆/秒，GPU） | 2.9 分鐘（174.0 秒，747 筆/秒，GPU） |
| 索引記憶體（`IndexFlatIP`，float32） | 190 MiB（`games.faiss` 檔案 190.5 MiB） | 190 MiB（檔案 190.5 MiB） |
| 查詢編碼延遲（GPU） | 中位數 7.40 ms、p95 11.11 ms | 中位數 8.25 ms、p95 11.73 ms |
| 查詢編碼延遲（CPU，Colab） | 中位數 23.79 ms、p95 31.75 ms | 中位數 19.54 ms、p95 25.90 ms |
| FAISS 單筆檢索延遲（CPU） | 中位數 16.47 ms、p95 18.02 ms | 中位數 17.85 ms、p95 20.83 ms |
| 編碼（GPU）+ 檢索 | 中位數 23.89 ms、p95 28.05 ms | 中位數 25.93 ms、p95 31.96 ms |
| FAISS 批次 64 筆（CPU） | 1,047.7 ms | 1,150.5 ms |

兩組模型架構相同，延遲與記憶體理論上一致；表中的差異（例如 GPU 查詢編碼 7.40 與 8.25 ms）在同一份 notebook 重跑兩次的波動範圍內，**不代表微調影響速度**。

注意：Colab 的 CPU 與展示用的機器不同，數字僅供參考；同一份 notebook 重跑兩次的結果略有差異（例如 CPU 查詢編碼中位數分別為 16.79 與 23.79 ms），正式數字請多次量測再取代表值；Python 程序整體記憶體（含模型、資料表）請另行在 API 程序上量測。
