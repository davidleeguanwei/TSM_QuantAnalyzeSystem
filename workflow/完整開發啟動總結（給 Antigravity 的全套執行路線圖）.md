至此，你的 **`specs/` 規格書體系（`00` 到 `04` 共五份完整規格）** 已經全部設計完畢！在 Antigravity 中，你可以按照以下節奏，分 4 個回合讓 Agent 穩紮穩打地把整個系統建起來：

1. **回合 1（建骨架與資料契約）**：  
    將五份 `.md` 放入 `specs/` 資料夾，要求 Antigravity 依 `00_SYSTEM_SPEC.md` 建立目錄、`requirements.txt`、`.env.example` 與 `models/schemas.py`。
2. **回合 2（資料擷取與量化引擎）**：  
    要求 Antigravity 依 `01_DATA_INGESTION.md` 與 `02_QUANT_ENGINE.md` 實作 `services/` 與 `engines/quant_filter.py`，並跑通單元測試。
3. **回合 3（AI 評估大腦）**：  
    要求 Antigravity 依 `03_AI_AGENT_EVAL.md` 實作 `prompts/submartingale_eval.md` 與 `engines/ai_evaluator.py`（接上你的 Gemini 2.5 Pro API Key），跑通測試。
4. **回合 4（前端儀表板與自動推播）**：  
    要求 Antigravity 依 `04_DASHBOARD_ALERT.md` 實作 `services/pipeline.py`、`services/notifier.py`、`runner.py` 與 `app.py`，最後執行 `streamlit run app.py` 即可看到完整畫面。
    
5. **回合 5**：`05_BACKTEST_ENGINE.md` → 零前視偏差盲測回測引擎

整套規格書已經準備就緒！在把規格交給 Antigravity 開始寫程式之前，你還需要我幫你補齊以下哪一項啟動檔案，方便你直接開工？