# 01_DATA_INGESTION: 台/美股行情與線上資訊集 ($\mathcal{F}_t$) 擷取規格

## 1. 模組目標與職責邊界 (Objective & Scope)
本模組負責從外部資料源獲取台股（TWSE/TPEx）與美股（NYSE/NASDAQ）的**歷史還原權息日 K 線數據**，以及代表當前最新市場資訊集（$\mathcal{F}_t$）的**近 30 天線上新聞與財報摘要**，並將兩者統一封裝為 `models/schemas.py` 定義的 `StockRawBundle` 格式。

### 職責邊界 (Guardrails)
- **只做擷取與清洗**：本模組不得進行任何對數報酬率計算、統計檢定或 LLM 推論。
- **防呆與快取**：必須實作本地端短期快取（當日已抓取之數據不重複請求外部 API），並對 API 斷線與 Rate Limit 實作指數退避重試（Exponential Backoff）。

---

## 2. 輸入與輸出契約 (Input / Output Contract)
- **輸入參數**：
  - `ticker: str`（原始代號，台股如 `"2330"` 或 `"2330.TW"`，美股如 `"NVDA"`）
  - `market: MarketType`（`"TW"` 或 `"US"`）
  - `lookback_days: int = 365`（預設抓取過去 1 年歷史日線，確保交易日筆數 $\ge 200$ 筆）
  - `fetch_news: bool = True`（是否同步執行 Tavily 線上搜尋；在全市場掃描初篩時可設為 `False` 以節省搜尋額度）
- **輸出格式**：`StockRawBundle`（定義於 `models/schemas.py`）
- **例外處理**：若清理後的有效交易日筆數 `< 60` 筆，必須拋出 `InsufficientDataError`，由上層排程器記錄並跳過該標的，嚴禁回傳不完整數據。

---

## 3. 台/美股行情擷取規格 (`services/tw_fetcher.py` & `us_fetcher.py`)

### 3.1 台股代號標準化與還原權息 (`tw_fetcher.py`)
1. **上市/上櫃後綴自動解析**：
   - 若輸入純數字代號（如 `"2330"` 或 `"8069"`），需透過 FinMind `TaiwanStockInfo` 對照表或動態試探機制，自動補齊為 Yahoo Finance 標準格式：上市補 `.TW`（如 `2330.TW`），上櫃補 `.TWO`（如 `8069.TWO`）。
2. **雙資料源備援與還原權息機制**：
   - **主資料源 (`yfinance`)**：呼叫 `yf.Ticker(std_ticker).history(period="1y", auto_adjust=True)`。設定 `auto_adjust=True` 後，回傳的 `Close` 欄位即為已還原除權息價格。
   - **備援與名稱對照 (`FinMind`)**：透過 FinMind API 取得股票中文名稱（如 `"台積電"`），若 `yfinance` 發生網路異常或回傳空值，則改用 FinMind `TaiwanStockPrice` 搭配 `TaiwanStockDividendResult` 計算還原股價。
3. **數據清洗規則**：
   - 過濾 `Volume == 0` 的非交易日或異常停牌日。
   - 檢查相鄰兩日收盤價跳動幅度：若單日跌幅超過 `15%`（台股漲跌幅限制為 10%），系統需發出 `Warning` 日誌，確認是否發生未還原的除權息或減資事件。

### 3.2 美股行情擷取 (`us_fetcher.py`)
1. **資料源 (`yfinance`)**：
   - 呼叫 `yf.Ticker(ticker).history(period="1y", auto_adjust=True)`。
   - 透過 `ticker_obj.info.get("shortName")` 取得英文公司全名（如 `"NVIDIA Corporation"`），供後續新聞搜尋使用。
2. **數據清洗規則**：
   - 移除 `NaN` 與盤後異常零成交量列，確保日期格式統一轉換為 `YYYY-MM-DD` 字串。

---

## 4. 線上資訊集 $\mathcal{F}_t$ 雙語搜尋規格 (`services/web_searcher.py`)

本服務使用 `tavily-python` 執行精準財經檢索，為 Stage 3 的 AI Agent 提供判斷「正向漂移是否延續」的最新依據。

### 4.1 雙語查詢建構器 (Query Builder)
根據 `market` 參數動態生成搜尋關鍵字（Query）：
- **台股 (`market == "TW"`)**：
  - Query 1（基本面與財報）：`"{中文名稱} {純數字代號} 財報 法說會 營收 展望"`
  - Query 2（產業與風險）：`"{中文名稱} {純數字代號} 目標價 訂單 風險"`
- **美股 (`market == "US"`)**：
  - Query 1（財報與指引）：`"{ticker} {company_name} earnings report guidance revenue growth"`
  - Query 2（分析師與風險）：`"{ticker} {company_name} analyst rating catalyst headwinds"`

### 4.2 Tavily API 呼叫參數限制
- `search_depth`: `"advanced"`（確保抓取到財經報導內文而非僅有標題）
- `topic`: `"news"`（鎖定新聞與近期事件）
- `days`: `30`（嚴格限制只抓取近 30 天內的最新資訊集 $\mathcal{F}_t$）
- `max_results`: 每個 Query 最多取前 `4` 筆（單一股票合計最多 8 筆摘要）
- **去重與清洗**：依據 URL 去除重複新聞，並將每篇新聞的 `title` + `published_date` + `content` 截斷至 500 字元內，格式化為 `[YYYY-MM-DD] 標題：摘要內容` 存入 `StockRawBundle.news_snippets`。

---

## 5. 技術實作與效能規範 (Implementation & Performance)
1. **重試機制 (Retry Policy)**：使用 `tenacity` 套件裝飾所有外部請求函式，針對網路超時或 HTTP 429 錯誤，設定最多重試 `3` 次（間隔 `2s -> 4s -> 8s`）。
2. **本地檔案快取 (Local Cache)**：在專案根目錄建立 `.cache/market_data/`，以 `{ticker}_{YYYY-MM-DD}.json` 命名快取檔。當日重複執行分析時直接讀取本地 JSON，將 API 延遲降至 0 秒。
3. **非同步支援 (Asyncio)**：批次抓取多檔股票新聞時，使用 `asyncio.Semaphore(5)` 限制併發數為 5，避免觸發 Tavily 或 Yahoo Finance 的頻率限制。

---

## 6. 驗收標準與單元測試 (`tests/test_data_ingestion.py`)
完成程式碼後，必須通過以下 4 項自動化測試：
1. **台股上市/上櫃測試**：輸入 `"2330"`（上市）與 `"8069"`（上櫃，元太），系統必須正確識別 `.TW` 與 `.TWO`，回傳筆數 $\ge 200$ 筆且 `name` 包含中文名稱。
2. **美股標準化測試**：輸入 `"AAPL"`，確認 `market == "US"` 且所有 `PricePoint.date` 皆符合 `YYYY-MM-DD` 正則表達式。
3. **雙語新聞檢索測試**：針對 `"2330"` 呼叫 `web_searcher`，確認 `news_snippets` 非空且內容包含繁體中文財經資訊；針對 `"NVDA"` 呼叫時內容包含英文財經資訊。
4. **異常防呆測試**：輸入不存在的代號 `"999999"`，確認模組能優雅拋出 `InsufficientDataError` 而非程式崩潰。
