**目標**：完成全系統組裝，建立漏斗節流管線、互動網頁介面、CLI 排程器與 Telegram/Line 推播功能。

# 03_prompt
請閱讀 `@specs/00_SYSTEM_SPEC.md` 與 `@specs/04_DASHBOARD_ALERT.md`，完成第四階段的系統整合與介面開發：

1. **預設觀察名單與漏斗管線**：
   - 建立 `configs/tw_watchlist.txt`（填入 20 檔具代表性的台股大型流動性標的純數字代號，如 `2330, 2317, 2454, 2308, 2382` 等）與 `configs/us_watchlist.txt`（填入 20 檔美股大型標的代號，如 `NVDA, MSFT, AAPL, AMZN, META, AVGO` 等）。
   - 實作 `services/pipeline.py`：遵循「純價格快篩（`fetch_news=False`） -> 鎖定量化初篩 Top N -> 補抓新聞並執行 AI 評估」的三步漏斗節流邏輯，並將結果持久化存為 `data/reports/{market}_{YYYY-MM-DD}.json`。
2. **Streamlit 互動儀表板 (`app.py`)**：
   - 實作側邊欄（台/美股市場切換、Watchlist 編輯器、p-value 與 Top N 滑桿、立即掃描與載入歷史報告按鈕）。
   - 實作主畫面（頂部 KPI 卡片、可排序的高亮狀態排行榜總表、點擊單一標的展開 `plotly` 還原股價與理論期望漂移軌道圖 + AI 催化劑/風險剖析報告、底部合規免責聲明）。
3. **推播通知與自動化排程 (`services/notifier.py`, `runner.py`, `.github/workflows/daily_scan.yml`)**：
   - 實作 `services/notifier.py`，支援 Telegram Bot API 與 Line Messaging API 推播（僅推播 `STRONG`/`MODERATE` 且總分 $\ge 70$ 的標的，並做好 Markdown 特殊字元跳脫處理）。
   - 實作 `runner.py` CLI 入口（支援 `--market`, `--watchlist`, `--notify` 參數）以及 `.github/workflows/daily_scan.yml` 排程檔。

【完成標準】
- 撰寫並執行 `tests/test_pipeline_and_notify.py`（驗證漏斗節流呼叫次數、JSON 持久化反序列化、推播 Dry-Run 格式化）。
- 執行完整測試套件 `pytest tests/` 確保所有 4 個測試模組皆綠燈通過，最後測試啟動 `streamlit run app.py --server.headless true` 確認無任何啟動報錯。

