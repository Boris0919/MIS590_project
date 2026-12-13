# MIS590_project
This is for MIS590 Group1 IR system project

# Steam 遊戲語意檢索（前端 + API）

IR 專案的 Streamlit 前端與 Flask API，目前使用**假資料**。
同一個查詢會對每個 model 各發一個 request（並行），並排顯示 BM25（baseline）與 SBERT 的結果。

## 執行方式

```bash
pip install -r requirements.txt
python api.py            # 終端機 1：Flask，http://127.0.0.1:5001
streamlit run app.py     # 終端機 2：前端畫面
```

## API 規格

`GET /health` → `{"status": "ok", "mode": "mock"}`

`POST /search`

```json
{ "query": "Relaxing open-world exploration game", "model": "bm25", "top_k": 5 }
```

`model`：`bm25` | `sbert` | `sbert_ft`。`top_k`：1–50。

```json
{
  "query": "...", "model": "bm25", "total": 1, "latency_ms": 12.5,
  "results": [{
    "game_id": "12345", "name": "...", "description": "...",
    "score": 7.82, "rank": 1,
    "header_image": null, "steam_url": "https://store.steampowered.com/app/12345/"
  }]
}
```

錯誤時回傳 `{"error": "..."}`，狀態碼 400（請求不合法）或 503（retriever 執行失敗）。

## 接入真實資料

只需要改 `api.py`（搜尋 `TODO`），其他部分都不用動。

| 標註 | 函式 | 負責人 |
|---|---|---|
| `TODO(B)` | `retrieve_bm25()` | B，BM25 |
| `TODO(C)` | `retrieve_sbert()` | C，SBERT + FAISS |
| `TODO(D)` | `RETRIEVERS["sbert_ft"]` | D，微調模型 |
| `TODO(A)` | `get_game_metadata()` | A，清洗後的遊戲資料 |

所有 retriever 使用相同介面，**只回傳 id 和分數**；名稱、簡介、圖片由 `api.py` 從 A 的資料補上：

```python
search(query: str, top_k: int) -> list[tuple[str, float]]   # [(game_id, score), ...]，分數高的在前
```

給 B、C、D 的注意事項：
- 索引和模型在 Flask 啟動時載入一次，不要每次查詢才載入。
- `game_id` 必須是字串，且要存在於 A 的資料中，否則該筆結果會被跳過。
- 不同 model 的分數不能直接比較（BM25 沒有上限，SBERT 是餘弦相似度），前端以排名比較。

## 前端

側邊欄「Models to show」用勾選決定要顯示哪些模型（BM25 / SBERT / SBERT fine-tuned，預設勾 BM25 + SBERT），可同時顯示 1–3 個：1 個時全寬，2 個時左右並排，3 個時三欄（卡片改成封面在上、文字在下）。**只有按下 Search 才會呼叫 API**：之後改勾選、Top-K 或篩選條件都不會送出請求，畫面上的結果也不變（會出現「Settings changed」提示），下一次按 Search 才套用新設定。上方會列出各模型兩兩之間的重疊數，卡片上的「also in …」標示這款遊戲還出現在哪些模型的結果中。

每筆結果是一張卡片：封面圖（`header_image`；若為空則改用 Steam 的標準封面 `.../apps/<app_id>/header.jpg`，再失敗就顯示遊戲名稱）、排名與名稱、價格／多人／分數標籤、簡介（超過 320 字會截斷，滑鼠移上去可看全文），以及「View on Steam」按鈕連到商店頁。

`app.py` 只透過 API 取得資料。如果伺服器位置改變，在側邊欄修改 API URL 即可。
`render_game_card()` 是唯一讀取結果欄位的地方，若欄位有增減或改名（例如加上 `price`），只需要改這個函式。