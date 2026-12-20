**目標**：平行完成 Stage 1（台/美股還原權息股價＋Tavily 雙語新聞）與 Stage 2（對數報酬率＋單尾 t 檢定），並透過單元測試驗證數學正確性。

# 01_prompt
請閱讀 `@specs/00_SYSTEM_SPEC.md`、`@specs/01_DATA_INGESTION.md` 與 `@specs/02_QUANT_ENGINE.md`，並參考已建立的 `models/schemas.py`，實作資料擷取層與量化計算引擎：

1. **Stage 1 資料擷取層 (`services/`)**：
   - 實作 `services/tw_fetcher.py`：支援台股上市（`.TW`）與上櫃（`.TWO`）自動辨識，強制使用還原權息收盤價（`auto_adjust=True`），並實作單日漲跌幅超過 15% 的除權息異常警告日誌。
   - 實作 `services/us_fetcher.py`：擷取美股還原權息日線與英文公司全名。
   - 實作 `services/web_searcher.py`：串接 Tavily API 執行雙語財經新聞檢索（限制近 30 天、URL 去重、截斷 500 字元），並為所有外部請求加上 `tenacity` 重試機制與 `.cache/market_data/` 當日 JSON 本地快取。
2. **Stage 2 量化檢定引擎 (`engines/quant_filter.py`)**：
   - 嚴格依照 `02_QUANT_ENGINE.md` 第 3、4 節的數學公式實作：強制時間升序排序、日對數報酬率（消除波動率拖累）、單尾 t 檢定（`scipy.stats.ttest_1samp(..., alternative='greater')`）、最大回撤、60 日滾動視窗穩定度（`positive_window_ratio`）、短期體制轉變雙濾網（`return_60d > 0.0` 且 `volatility_spike_ratio <= 1.4`）以及加權 `quant_score`。
   - 嚴禁引入任何 LLM 呼叫；對零波動率（`s == 0`）與非正數價格做好防呆。

【完成標準】
- 撰寫 `tests/test_data_ingestion.py`（涵蓋台股上市/上櫃、美股、雙語新聞、無效代號異常測試）與 `tests/test_quant_engine.py`（涵蓋強勢 Submartingale、零漂移隨機漫步、高檔見頂動能背離、波動率突增崩盤、零波動邊界測試）。
- 請在終端機執行 `pytest tests/test_data_ingestion.py tests/test_quant_engine.py`（若無外部 API Key 請為外部請求加上 Mock 測試），確保所有測試 100% 通過後再回報。

