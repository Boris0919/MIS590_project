# 向量模型與索引（負責人：C）

本資料夾（`sbert/`）負責 SBERT 語意檢索：把遊戲的 `doc_text` 用 `all-MiniLM-L6-v2` 編碼成向量，建立 FAISS `IndexFlatIP` 索引，並提供與 `api.py` 相同介面的 retriever，讓使用者輸入自然語言查詢後找出語意最相近的遊戲。

## 檔案一覽

| 檔案 | 說明 | 是否在 repo |
|---|---|---|
| `sbert/sbert_retriever.py` | 建索引函式 `build_index` 與檢索類別 `SbertRetriever`，介面與 `api.py` 的 retriever 相同 | 是 |
| `sbert/notebooks/W2_C_MiniLM_FAISS_full_colab.ipynb` | Colab notebook：全量編碼、建 `IndexFlatIP`、驗證對齊、量測延遲與記憶體、存檔、測試 retriever（改 `DATA_NAME` 也可用 2,000 筆小樣本測試） | 是 |
| `games.faiss` | FAISS `IndexFlatIP` 索引（向量搜尋用） | 否（太大，見下方） |
| `app_ids.npy` | 索引位置 → `app_id` 的對照表 | 否（與 `games.faiss` 成組，一起放 Drive） |
| `emb.npy` | 所有遊戲的原始向量（`float32`） | 否（太大，見下方） |
| `index_info.json` | 索引的說明（模型、筆數、維度、建立時間） | 否（跟索引一起放 Drive） |

## 整體流程

```
【建索引（離線，做一次）】
games_clean.parquet 的 doc_text ──► all-MiniLM-L6-v2 編碼 ──► emb.npy
                                                              └─► games.faiss
games_clean.parquet 的 app_id   ───────────────────────────────► app_ids.npy

【查詢（線上，每次請求）】
使用者查詢 ──► 同一個模型編碼 ──► games.faiss 搜尋 ──► 位置編號
                                                          └─► app_ids.npy 查表 ──► game_id（字串）
```

遊戲名稱、簡介、封面圖等文字資料**不在**索引檔裡，仍由 `api.py` 讀取 `data/games_clean.parquet` 取得。

## 索引檔內容

三個檔案**必須成組使用**（同一個模型、同一份資料、同一個順序）。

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

## 如何使用

以下指令都在 repo 最外層執行。

### 1. 取得索引檔（建議）

從 Google Drive 下載 `index_sbert` 資料夾，放到 `data/index/sbert/`（`data/index/` 已列入 `.gitignore`）。連結：`https://drive.google.com/drive/folders/1VnsrtNuqmwROia1v0TIh2V9ttl80GOZb?usp=drive_link`

### 2. 或自行建索引（有 GPU 較快，建議在 Colab 執行）

```bash
pip install faiss-cpu sentence-transformers pandas pyarrow
python sbert/sbert_retriever.py --parquet data/games_clean.parquet \
    --model sentence-transformers/all-MiniLM-L6-v2 --out data/index/sbert
```

微調模型完成後，換 `--model` 與 `--out`（例如 `data/index/sbert_ft`）再建一份。

### 3. 查詢

```python
from sbert.sbert_retriever import SbertRetriever

r = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",
                   "data/index/sbert/games.faiss",
                   "data/index/sbert/app_ids.npy")
r("relaxing open-world exploration game", 5)
# -> [("123456", 0.62), ("789012", 0.58), ...]   (game_id 字串, 相似度)，由高到低
```

### 4. 在 `api.py` 的接法

`api.py` 啟動時載入一次；若找不到索引檔，會退回 mock，讓沒有索引檔的組員也能跑 API。

```python
INDEX_DIR = Path(__file__).resolve().parent / "data" / "index" / "sbert"
try:
    from sbert.sbert_retriever import SbertRetriever
    SBERT = SbertRetriever("sentence-transformers/all-MiniLM-L6-v2",
                           INDEX_DIR / "games.faiss", INDEX_DIR / "app_ids.npy")
except (FileNotFoundError, RuntimeError, ImportError, OSError) as e:
    print(f"[sbert] real retriever unavailable ({e}); using mock")
    SBERT = None

def retrieve_sbert(query, top_k):
    return SBERT(query, top_k) if SBERT is not None else _retrieve_sbert_mock(query, top_k)
```

`"sbert_ft"` 用同一個類別，換成微調模型的路徑與對應的索引資料夾（`data/index/sbert_ft/`）。

## 設計與約定

- **文本欄位**：用 `doc_text`（順序 Title → Genres → Tags → Description → Features），與 BM25 相同，比較才公平。不斷詞，直接把完整文本交給模型。
- **模型**：`sentence-transformers/all-MiniLM-L6-v2`，384 維，`max_seq_length` = 256 tokens。
- **ID**：parquet 的 `app_id` 是整數，retriever 回傳的 `game_id` 是字串 `str(app_id)`。
- **順序**：不排序、不篩選。FAISS 的第 i 個向量 = parquet 的第 i 筆 = `app_ids.npy` 的第 i 個值。
- **介面**：`retriever(query: str, top_k: int) -> [(game_id: str, score: float)]`，由高到低。分數是 cosine 相似度，與 BM25 分數不能直接比較，UI 以名次比較。
- **價格／多人模式過濾**：在搜尋結果出來後再用 `price`、`is_free`、`is_multiplayer` 篩選（先多取一些再篩），不影響索引。目前 `sbert_retriever.py` 不含過濾（W3 加入）。

## Notebook 說明（`W2_C_MiniLM_FAISS_full_colab.ipynb`）

執行前先在 Colab 切換到 GPU 執行階段，再由上往下執行。

| Cell | 內容 |
|---|---|
| 1 | 安裝套件（`USE_GPU_FAISS` 開關：預設 `faiss-cpu`，`True` 改裝 `faiss-gpu-cu12`） |
| 2 | 匯入套件、確認 GPU 與版本 |
| 3 | 讀取 parquet，檢查是否符合全組約定（未重排、`app_id` 不重複、`doc_text` 無空值、筆數 130,020） |
| 4 | 載入模型、檢查 `doc_text` 是否超過 256 tokens、編碼成向量 |
| 5 | 建 `IndexFlatIP`、定義 `search`／`search_df`、對齊檢查（隨機 1,000 筆）、四類查詢試搜 |
| 6 | 用真實索引量測記憶體、編碼時間、查詢編碼與 FAISS 搜尋延遲 |
| 7 | 存檔到 Google Drive（`games.faiss`、`emb.npy`、`app_ids.npy`、`index_info.json`）並重新載入驗證 |
| 8 | 用 `sbert_retriever.py` 載入索引，驗證回傳格式與結果和 notebook 一致 |

## 注意事項

- `games.faiss` 與 `emb.npy` 各約 190 MiB，超過 GitHub 單檔 100 MB 上限，**不放進 repo**。
- 小樣本（2,000 筆）的索引只供測試：它是隨機抽樣，第 i 筆**不等於**完整資料的第 i 筆，不可搭配 `games_clean.parquet` 使用。
- **查詢與文件必須用同一個模型**。換成微調模型後，一定要用微調模型重新編碼所有遊戲並重建索引，不能沿用未微調的索引。
- `IndexFlatIP` 是暴力搜尋，結果最精確；記憶體約 N × 384 × 4 bytes（130,020 筆約 190 MiB）。
- `api.py` 在 `debug=True` 下 Flask 會啟動兩個程序，模型與索引會被載入兩次；啟動慢或記憶體不夠時，可改成 `use_reloader=False`。
- 在 `sbert_ft` 還沒接上 D 的模型之前，它會回傳與 `sbert` 相同的結果。
- 部署的機器可能沒有 GPU，`SbertRetriever` 會自動退回 CPU。

## 效能數據（Colab 初步量測；W3 G 量測、W6 在展示機器上正式量測後更新）

環境：Colab Tesla T4、130,020 筆、`IndexFlatIP`、未微調 `all-MiniLM-L6-v2`、`batch_size=128`。查詢延遲為 100 次（5 個查詢各 20 次，已熱機）的統計，不含 metadata 查詢與 HTTP。

| 項目 | 未微調 | 微調後 |
|---|---|---|
| 全量編碼時間 | 3.0 分鐘（177.7 秒，731 筆/秒，GPU） | |
| 索引記憶體（`IndexFlatIP`，float32） | 190 MiB（`games.faiss` 檔案 190.5 MiB） | |
| 查詢編碼延遲（GPU） | 中位數 7.40 ms、p95 11.11 ms | |
| 查詢編碼延遲（CPU，Colab） | 中位數 23.79 ms、p95 31.75 ms | |
| FAISS 單筆檢索延遲（CPU） | 中位數 16.47 ms、p95 18.02 ms | |
| 編碼（GPU）+ 檢索 | 中位數 23.89 ms、p95 28.05 ms | |
| FAISS 批次 64 筆（CPU） | 1,047.7 ms | |

注意：Colab 的 CPU 與展示用的機器不同，數字僅供參考；同一份 notebook 重跑兩次的結果略有差異（例如 CPU 查詢編碼中位數分別為 16.79 與 23.79 ms），正式數字請多次量測再取代表值；Python 程序整體記憶體（含模型、資料表）請另行在 API 程序上量測。
