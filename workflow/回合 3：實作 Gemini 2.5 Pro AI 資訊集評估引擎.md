**目標**：建立 LangGraph 狀態機與結構化輸出自我修正迴圈，完成量化與基本面評分的融合機制。

# 02_prompt
請閱讀 `@specs/00_SYSTEM_SPEC.md` 與 `@specs/03_AI_AGENT_EVAL.md`，實作階段三的 AI 評估大腦：

1. **系統提示詞檔**：依照 `03_AI_AGENT_EVAL.md` 第 4 節，建立 `prompts/submartingale_eval.md`，完整保留結構性破壞一票否決制、催化劑驗證、資訊不足處理與繁體中文輸出規範。
2. **LangGraph 評估狀態機 (`engines/ai_evaluator.py`)**：
   - 使用 `langgraph` 與 `litellm.acompletion`（預設讀取 `DEFAULT_LLM_MODEL`，即 `gemini/gemini-2.5-pro`，`temperature=0.1`）實作非同步評估流程，並用 `asyncio.Semaphore(1)` 控制並發速率（适配免費版 API 速率限制）。
   - 建立 `prepare_context` -> `llm_reasoning_node` -> `validate_and_guardrail` 三節點工作流：強制輸出符合 `AgentEvaluationResult` Pydantic 模型，並檢查是否包含「保證上漲」、「必買」等違規字眼；若驗證失敗自動將錯誤訊息回饋重試（最多 3 次），達上限則觸發安全的 Fallback 預設值。
   - 實作 `build_final_report` 函式，嚴格套用第 5 節的 `final_composite_score` 公式（包含 `BROKEN` 狀態的 `0.5` 懲罰係數）。

【完成標準】
- 撰寫 `tests/test_ai_evaluator.py`，涵蓋第 7 節要求的 3 項測試（正向催化劑延續、結構性破壞否決與懲罰係數驗證、違規字眼/Schema 錯誤自動重試迴圈）。
- 請在終端機執行 `pytest tests/test_ai_evaluator.py`，確認全部通過後回報。

