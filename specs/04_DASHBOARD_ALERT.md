# 04_DASHBOARD_ALERT: 互動儀表板、雙市場排程與推播規格

## 1. 模組目標與職責邊界 (Objective & Scope)
本模組負責串接 Stage 1（資料擷取）、Stage 2（量化檢定）與 Stage 3（AI 評估）的完整管線（Pipeline），提供兩種使用模式：
1. **互動式研究儀表板 (`app.py`)**：使用 Streamlit 建構網頁介面，支援使用者自訂台/美股觀察名單、即時執行掃描、檢視量化指標與 AI 基本面推演細節。
2. **自動化批次排程器 (`runner.py`)**：支援命令列參數（CLI）定時執行台股或美股盤後全自動掃描，將結果持久化儲存，並透過 **Telegram Bot** 或 **Line Messaging API** 推播高信心度的 Submartingale 標的摘要。

### 職責邊界 (Guardrails)
- **無業務邏輯重複**：`app.py` 與 `runner.py` 僅負責流程編排（Orchestration）、UI 渲染與外部通知發送，所有統計運算與 LLM 呼叫必須直接調用 `engines/` 與 `services/` 模組。
- **狀態持久化**：每日掃描產出的 `List[FinalStockReport]` 必須儲存為本地 JSON 檔案（`data/reports/{market}_{YYYY-MM-DD}.json`），確保重開網頁時無需重新消耗 API 額度即可瀏覽歷史報告。

---

## 2. 管線編排器規格 (`services/pipeline.py`)

建立統一的 `run_screening_pipeline(tickers: List[str], market: MarketType, top_n_for_ai: int = 10) -> List[FinalStockReport]` 函式，執行以下三步漏斗篩選（Funnel Filtering）以最佳化 API 成本：

1. **Step 1（純價格快篩）**：
   - 批次呼叫 Stage 1 擷取所有 `tickers` 的歷史股價，設定 **`fetch_news = False`**（此階段不呼叫 Tavily 搜尋，節省搜尋額度）。
   - 呼叫 Stage 2 `quant_filter.evaluate_batch()` 計算所有標的的量化指標。
2. **Step 2（候選股鎖定）**：
   - 過濾出 `is_statistically_submartingale == True` 的標的，並依 `quant_score` 由高到低排序，取前 `top_n_for_ai` 名（預設前 10 名）進入下一階段。
3. **Step 3（資訊集 \(\mathcal{F}_t\) 補齊與 AI 深度評估）**：
   - 僅針對這前 `top_n_for_ai` 名候選股，呼叫 `web_searcher` 抓取近 30 天新聞，再交由 Stage 3 `ai_evaluator` 進行評估，計算最終 `final_composite_score` 並依總分降序排列回傳。

---

## 3. Streamlit 互動儀表板規格 (`app.py`)

### 3.1 頁面佈局與側邊欄 (Sidebar Controls)
- **市場與股票池設定**：
  - 市場切換器：`Radio` 選項（`台股 (TW)` / `美股 (US)` / `雙市場混合 (ALL)`）。
  - 預設觀察名單（Watchlist）編輯器：`TextArea` 預載預設代表性標的（台股預設如 `2330, 2317, 2454, 2308, 2881`；美股預設如 `NVDA, MSFT, AAPL, AMZN, META, AVGO`），允許使用者自由增減代號或匯入 CSV。
- **篩選參數微調**：
  - `Slider`：單尾 p-value 上限（預設 `0.05`）。
  - `Slider`：進入 AI 深度評估的 Top N 數量（預設 `10`，範圍 `3–20`）。
- **執行按鈕**：
  - `[🚀 立即執行線上掃描]`：觸發 `run_screening_pipeline` 並顯示即時進度條（`st.progress`）。
  - `[📂 載入最近一次歷史報告]`：直接讀取 `data/reports/` 最新 JSON 檔秒開畫面。

### 3.2 主畫面視覺化區塊 (Main View)
1. **頂部 KPI 摘要卡片 (`st.metric`)**：
   - 掃描標的總數 / 通過量化檢定家數 / AI 判定 `STRONG` 家數 / 最高綜合得分標的。
2. **Submartingale 排行榜總表 (`st.dataframe`)**：
   - 顯示欄位：`排名`、`代號`、`名稱`、`市場`、`綜合總分`、`量化分數`、`AI延續評分 (1-10)`、`AI判定狀態 (Badge)`、`年化對數報酬率`、`單尾 p-value`、`夏普比率`、`最大回撤`。
   - 支援依任意欄位排序，並對 `BROKEN` 狀態以紅色警示標記，`STRONG` 以綠色標記。
3. **單一標的深度剖析抽屜 (`st.expander` 或分頁選擇器)**：
   - **左欄（量化漂移圖表）**：使用 `plotly` 繪製該股票過去 1 年「還原收盤價走勢 + 60 日移動平均線 + 理論期望漂移軌道（Expected Drift Cone）」。
   - **右欄（AI 資訊集 \(\mathcal{F}_t\) 推論報告）**：條列展示 `fundamental_catalysts`（正向催化劑）、`structural_risks`（結構性風險）與 `reasoning_summary`（推論摘要），並附上可展開的原始新聞來源清單。
4. **合規免責聲明頁尾**：
   - 頁面底部固定顯示：「*免責聲明：本系統產出之統計檢定與 AI 評估報告僅供量化研究與資訊整理參考，不構成任何形式之投資買賣建議。*」

---

## 4. 自動化排程與即時推播規格 (`runner.py` & `services/notifier.py`)

### 4.1 命令列介面 (`runner.py`)
支援以下 CLI 參數，方便搭配 Crontab 或 GitHub Actions 定時觸發：
```bash
# 範例 1：台灣時間每日 14:30 執行台股盤後掃描並推播
python runner.py --market TW --watchlist configs/tw_watchlist.txt --notify

# 範例 2：台灣時間每日 06:00 執行美股盤後掃描並推播
python runner.py --market US --watchlist configs/us_watchlist.txt --notify
```

### 4.2 推播通知器 (`services/notifier.py`)
支援 **Telegram Bot API**（優先推薦，完全免費且支援 Markdown 排版）與 **Line Messaging API**（Channel Access Token Push Message），從 `.env` 讀取金鑰（若未設定則自動跳過推播並記錄日誌）：

- **推播過濾條件**：僅推播 `submartingale_verdict` 為 `"STRONG"` 或 `"MODERATE"` 且 `final_composite_score >= 70` 的標的（若當日無符合標的，則發送簡短「今日無新增高信心 Submartingale 標的」通知）。
- **推播訊息格式範本**：
  ```text
  📈 【Submartingale 雙市場量化日報】({market} | {date})
  共掃描 {total_count} 檔，篩選出 {pass_count} 檔高期望漂移標的：

  1️⃣ {ticker} {name}｜總分：{final_composite_score}
     • 量化：年化對數報酬 {annualized_log_return:.1%} | t-stat: {t_statistic:.2f}
     • AI評估：{submartingale_verdict} ({drift_continuation_score}/10分)
     • 核心動能：{fundamental_catalysts[0]}
     • 潛在風險：{structural_risks[0]}
  ...
  ⚠️ 僅供量化研究參考，非投資建議。
  ```

---

## 5. GitHub Actions 自動化排程範本 (`.github/workflows/daily_scan.yml`)
在專案中內建 GitHub Actions 工作流設定檔，讓使用者即使不租用雲端主機，也能利用 GitHub 免費排程每日自動跑完掃描並推送到手機 Telegram：
- **排程設定**：
  - 台股排程：`cron: '30 6 * * 1-5'`（UTC 06:30 = 台灣時間週一至週五 14:30）
  - 美股排程：`cron: '0 22 * * 1-5'`（UTC 22:00 = 台灣時間週二至週六 06:00）
- **Secrets 注入**：從 GitHub Repository Secrets 讀取 `GEMINI_API_KEY`、`TAVILY_API_KEY`、`TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`。

---

## 6. 驗收標準與整合測試 (`tests/test_pipeline_and_notify.py`)
完成程式碼後，必須通過以下 3 項整合測試：
1. **漏斗節流測試**：輸入 5 檔股票進行 `run_screening_pipeline(..., top_n_for_ai=2)`，驗證 `web_searcher` 與 `ai_evaluator` 最多只被呼叫 `2` 次，確保 API 成本控制有效。
2. **報告持久化測試**：執行完成後，確認 `data/reports/` 目錄下正確生成合法的 JSON 檔案，且可被 Pydantic `FinalStockReport` 無誤反序列化載入。
3. **推播格式化與 Dry-Run 測試**：在 `dry_run=True` 模式下呼叫 `notifier.send_report()`，驗證生成的推播文字包含正確的股票代號、分數與免責聲明，且不會因特殊字元（如 `&` 或 `_`）導致 Telegram Markdown 解析失敗。
