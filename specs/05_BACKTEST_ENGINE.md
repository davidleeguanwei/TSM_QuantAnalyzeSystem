# 05_BACKTEST_ENGINE: 零前視偏差時點回測 (Point-in-Time Backtest) 規格

## 1. 模組目標與職責邊界 (Objective & Scope)
本模組用於驗證系統在歷史特定時間點 $T_0$ 所篩選出的高分 Submartingale 標的，在經過一段持有期（Holding Period，例如 $H = 126$ 個交易日，約 6 個月）到達驗證點 $T_1$ 時，其實際未來表現是否真的符合 $S_{T_1} > S_{T_0}$ 且具備顯著正期望報酬（Realized Positive Drift）。

### 職責邊界與防作弊鐵律 (Anti-Lookahead Guardrails)
1. **嚴格時間切片 (Strict Temporal Slicing)**：模擬在 $T_0$ 決策時，量化引擎**絕對禁止**讀取任何日期大於 $T_0$ 的價格數據。
2. **新聞時間戳過濾 (Timestamp Filtering)**：歷史新聞檢索必須強制限制在 $[T_0 - 30\text{天}, T_0]$ 區間內，凡是發表日期晚於 $T_0$ 的報導必須在進入 LLM 前被程式硬性過濾。
3. **LLM 盲測遮罩 (Blind Anonymization)**：為防止 Gemini 2.5 Pro 憑藉內建歷史記憶作弊，回測模式下傳入 AI 的股票代號與名稱必須替換為匿名代號（如 `ASSET_01`），並遮罩新聞中的具體西元年/民國年與絕對股價數字。

---

## 2. 輸入與輸出契約 (Input / Output Contract)
- **回測設定 (`BacktestConfig`)**：
  - `tickers: List[str]`（觀察名單股票池）
  - `market: MarketType`（`"TW"` 或 `"US"`）
  - `evaluation_dates: List[str]`（歷史評估切點清單，如 `["2025-03-31", "2025-06-30", "2025-09-30"]`）
  - `holding_days: int = 126`（向前驗證天數，預設 126 個交易日 $\approx 6$ 個月）
  - `enable_ai_blind_test: bool = True`（若為 `False` 則僅執行純量化 Walk-Forward 回測，零 LLM 成本）
- **單一標的回測紀錄 (`BacktestTradeRecord`)**：
  - `eval_date: str` ($T_0$)
  - `exit_date: str` ($T_1$)
  - `ticker: str`（真實代號，僅供最終統計顯示，不傳給 LLM）
  - `price_at_t0: float`（$T_0$ 還原收盤價）
  - `price_at_t1: float`（$T_1$ 還原收盤價）
  - `realized_log_return: float`（$\ln(S_{T_1} / S_{T_0})$）
  - `is_winner: bool`（$S_{T_1} > S_{T_0}$）
  - `quant_score: float`
  - `ai_verdict: Optional[VerdictType]`
  - `final_composite_score: float`
- **總結報告 (`BacktestSummaryReport`)**：
  - `total_signals: int`（總觸發次數）
  - `overall_win_rate: float`（整體勝率 $S_{T_1} > S_{T_0}$ 比例）
  - `mean_realized_log_return: float`（平均樣本外對數報酬率）
  - `strong_verdict_win_rate: float`（AI 判定為 `STRONG` 的子集合勝率）
  - `broken_verdict_win_rate: float`（被 AI 判定為 `BROKEN` 攔截的子集合實際勝率，用於驗證避險有效性）

---

## 3. 核心實作邏輯 (`engines/backtester.py`)

### 3.1 歷史價格切片器 (`slice_historical_bundle`)
1. 一次性抓取目標股票過去 3 年的完整還原權息歷史日線，存入本地快取避免重複下載。
2. 針對每個評估切點 $T_0$：
   - 往前截取 $[T_0 - 365\text{日}, T_0]$ 的價格序列（至少需 60 個交易日），封裝為 `StockRawBundle` 交給 Stage 2 `quant_filter`。
   - 往後尋找 $T_0$ 之後第 `holding_days` 個交易日作為 $T_1$，取得真實結算價 $S_{T_1}$（若 $T_1$ 尚未到達當前日期，則跳過該切點）。

### 3.2 歷史新聞時間機器與盲測遮罩 (`fetch_historical_blind_news`)
1. **時間區間限制**：呼叫 Tavily Search API 時，明確帶入 `start_date = (T_0 - 30天).strftime("%Y-%m-%d")` 與 `end_date = T_0`。
2. **二次時間戳清洗**：檢查每筆回傳新聞的 `published_date`，若解析失敗或日期 $> T_0$，立即剔除。
3. **盲測匿名化處理 (`anonymize_text`)**：
   - 使用正則表達式（Regex）將文本中的真實公司名稱、股票代號替換為 `"目標公司 (ASSET_X)"`。
   - 將文本中的西元年（如 `2024`, `2025`）與民國年（如 `113年`, `114年`）替換為 `"[YEAR]"`，避免模型透過年份推敲未來股價走勢。

### 3.3 對照組比較指標 (Ablation Comparison)
回測報告必須同時輸出兩組對比數據，以量化 AI 評估器的真實貢獻度：
- **基準組（Quant-Only）**：所有 `quant_score >= 70` 的標的之平均勝率與報酬。
- **混合組（Quant + AI Filter）**：經過 AI 評估後 `final_composite_score >= 70` 且 `submartingale_verdict != "BROKEN"` 的標的之平均勝率與報酬。

---

## 4. 驗收標準與單元測試 (`tests/test_backtester.py`)
完成程式碼後，必須通過以下 3 項自動化測試：
1. **防前視偏差時間切片測試**：驗證 `slice_historical_bundle` 在 $T_0 = \text{"2025-06-30"}$ 時，回傳的 `StockRawBundle.prices` 中最大日期絕對小於或等於 `"2025-06-30"`。
2. **盲測遮罩正則測試**：輸入包含 `"台積電 (2330) 在 2025 年營收大增"` 的測試字串，驗證 `anonymize_text` 能正確轉換為 `"目標公司 (ASSET_X) 在 [YEAR] 年營收大增"`，完全不洩漏實體名稱與年份。
3. **模擬全流程回測統計測試**：使用合成的 2 年歷史價格數據執行 `run_backtest(enable_ai_blind_test=False)`，驗證 `BacktestSummaryReport` 能正確計算 `overall_win_rate` 與 `mean_realized_log_return`。
