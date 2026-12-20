# 03_AI_AGENT_EVAL: AI Agent 資訊集 (\(\mathcal{F}_t\)) 延續性評估規格

## 1. 模組目標與職責邊界 (Objective & Scope)
本模組接收 Stage 1 的 `StockRawBundle`（包含最新新聞與財報摘要 \(\mathcal{F}_t\)）與 Stage 2 的 `QuantCheckResult`（歷史統計檢定結果），驅動 **Gemini 2.5 Pro** 執行基本面與事件驅動推論，判斷該標的過去展現的 Submartingale 正向漂移在未來 6 個月內是否具備**延續性（Drift Continuation）**，最終輸出標準化的 `AgentEvaluationResult` 與整合後的 `FinalStockReport`。

### 職責邊界 (Guardrails)
- **只評估通過初篩之標的**：為控管 LLM API 成本與執行時間，預設僅對 `quant.is_statistically_submartingale == True`（或排名前 Top N）的候選股啟動 AI 評估。
- **嚴格結構化輸出 (Strict Schema Enforcement)**：輸出必須百分之百符合 `AgentEvaluationResult` Pydantic 模型，嚴禁回傳自由文本或帶有 Markdown 雜訊的殘缺 JSON。
- **語言本地化對齊**：無論輸入新聞為英文（美股）或中文（台股），AI 輸出的 `fundamental_catalysts`、`structural_risks` 與 `reasoning_summary` **統一使用繁體中文**，方便使用者於儀表板閱讀。

---

## 2. 輸入與輸出契約 (Input / Output Contract)
- **輸入資料**：
  - `bundle: StockRawBundle`
  - `quant: QuantCheckResult`
- **輸出格式**：
  - 單一評估結果：`AgentEvaluationResult`（定義於 `models/schemas.py`）
  - 整合報告：`FinalStockReport`（定義於 `models/schemas.py`）

---

## 3. LangGraph Agent 狀態機與工作流 (`engines/ai_evaluator.py`)

本模組使用 `langgraph` 建構一個具備自我修正迴圈（Validation & Retry Loop）的評估圖譜，確保在極端情況下也不會因 LLM 格式錯誤導致整個批次排程中斷：

```text
[Start] 
   │
   ▼
[Node 1: prepare_context] 
   └── 檢查 news_snippets 是否為空；組裝量化錨點與新聞資訊集 F_t Prompt
   │
   ▼
[Node 2: llm_reasoning_node] 
   └── 呼叫 LiteLLM (gemini/gemini-2.5-pro, temperature=0.1) + Structured Output
   │
   ▼
[Node 3: validate_and_guardrail] 
   ├── 驗證 Pydantic Schema 與禁語檢查（如「保證獲利」、「必買」）
   ├── 若驗證失敗且 retry_count < 3 ──► 將錯誤訊息回饋給 Node 2 重新生成
   └── 若驗證通過 (或達重試上限觸發 Fallback) ──► [End: 產出 AgentEvaluationResult]
```

---

## 4. 執行期 System Prompt 與推理規範 (`prompts/submartingale_eval.md`)

`ai_evaluator.py` 必須載入以下系統提示詞（System Prompt），強制模型遵循計量基本面分析框架：

```markdown
# Role
你是一位專精於隨機過程（Stochastic Processes）與基本面研究的資深計量分析師。

# Objective
從數學定義上，若一檔股票為下鞅（Submartingale），代表在給定當前所有已知資訊集 \(\mathcal{F}_t\) 下，其未來條件期望價值大於現狀（\(E[S_{t+1} \mid \mathcal{F}_t] > S_t\)）。
量化引擎已經證實該標的在「過去一年」具備顯著的正向統計漂移（Positive Drift）。你的任務是檢視「近 30 天的最新市場資訊集 \(\mathcal{F}_t\)」，判斷支撐這股正向漂移的核心動能在未來 6 個月內是否依然成立。

# Input Context
- 股票代號與名稱：{ticker} ({name}) | 市場：{market}
- 歷史量化檢定數據：
  - 年化對數報酬率：{annualized_log_return:.2%}
  - 單尾 t 檢定統計量：{t_statistic:.2f} (p-value: {p_value:.4f})
  - 夏普比率：{sharpe_ratio:.2f} | 最大回撤：{max_drawdown:.2%}
  - 量化綜合得分：{quant_score} / 100
- 近 30 天最新資訊集 \(\mathcal{F}_t\)（新聞與財報摘要）：
{formatted_news_snippets}

# Evaluation Rules (嚴格推理準則)
1. **結構性破壞一票否決制 (Structural Break Check)**：
   若資訊集 \(\mathcal{F}_t\) 中出現「核心大客戶掉單、財報或財測大幅下修、關鍵技術被顛覆、重大財務造假或監管調查」，即使過去一年的 t-stat 極高，也代表隨機過程的參數已發生結構性改變（Regime Shift）。此時 `drift_continuation_score` 必須壓低至 `3` 分以下，且 `submartingale_verdict` 必須判定為 `BROKEN`。
2. **基本面催化劑驗證 (Catalyst Verification)**：
   檢查歷史上漲是否有實質基本面支撐（如營收 YoY 持續成長、AI/新產品放量、毛利率擴張、法人上調目標價）。若新聞顯示純屬無基本面之短期題材炒作，評分不得高於 `5` 分。
3. **資訊不足處理 (Insufficient News Handling)**：
   若提供的 `news_snippets` 為空或缺乏實質基本面資訊，不可自行捏造新聞，應將評分設為中性偏保守的 `5` 分，並在 `structural_risks` 中註明「近期缺乏公開基本面資訊驗證」。
4. **語言與合規要求**：
   所有欄位內容必須以**繁體中文**撰寫。嚴禁使用「保證上漲」、「穩賺不賠」、「強烈建議買進」等投資建議字眼，請使用「期望值延續性高」、「基本面動能支撐正向漂移」等客觀研究用語。

# Output Schema
請嚴格輸出符合 `AgentEvaluationResult` 結構的 JSON 物件。
```

---

## 5. 綜合評分融合公式 (`FinalStockReport` 計算)

在取得 `AgentEvaluationResult` 後，系統必須計算最終的 `final_composite_score`（0–100 分），公式如下：

1. **AI 分數正規化 ($S_{\text{ai}}$)**：
   $$S_{\text{ai}} = \text{drift\_continuation\_score} \times 10.0$$
2. **結構性破壞懲罰係數 ($W_{\text{penalty}}$)**：
   - 若 `submartingale_verdict == "BROKEN"`，則強制設定 $W_{\text{penalty}} = 0.5$（即使過去量化分數 100 分，總分也直接砍半，防止接刀）。
   - 其他狀態（`STRONG` / `MODERATE` / `WEAK`），$W_{\text{penalty}} = 1.0$。
3. **最終綜合得分 (`final_composite_score`)**：
   $$\text{final\_composite\_score} = \text{round}\Big(W_{\text{penalty}} \times (0.50 \times \text{quant\_score} + 0.50 \times S_{\text{ai}}), 2\Big)$$

---

## 6. 技術實作與容錯規範 (Implementation & Fault Tolerance)
1. **LLM 呼叫抽象化**：使用 `litellm.acompletion`（支援非同步並發），預設模型字串讀取環境變數 `DEFAULT_LLM_MODEL`（預設值 `"gemini/gemini-2.5-pro"`）。
2. **並發速率限制 (Rate Limiting)**：使用 `asyncio.Semaphore(3)` 控制同時向 LLM 發送的請求數量，避免觸發 API 每分鐘請求數限制（RPM Limit）。
3. **降級備援機制 (Graceful Fallback)**：若單一股票經過 3 次重試仍因 API 異常無法取得 AI 評估，不得中斷整批股票分析；應回傳預設的 Fallback `AgentEvaluationResult`（`drift_continuation_score = 5`, `submartingale_verdict = "WEAK"`, `reasoning_summary = "AI 評估服務暫時無法回應，僅保留量化檢定分數。"`）。

---

## 7. 驗收標準與單元測試 (`tests/test_ai_evaluator.py`)
完成程式碼後，必須通過以下 3 項自動化測試（可使用 Mock LLM 回應或真實 API 測試）：
1. **正向催化劑延續測試**：輸入高量化分數（`quant_score = 85`）搭配「營收創歷史新高、上調全年財測」的假新聞。驗證 `submartingale_verdict` 為 `"STRONG"`，且 `drift_continuation_score >= 8`。
2. **結構性破壞否決測試**：輸入極高量化分數（`quant_score = 92`）搭配「失去最大客戶訂單、下季營收預估腰斬」的假新聞。驗證 `submartingale_verdict == "BROKEN"`、`drift_continuation_score <= 3`，且最終 `final_composite_score` 觸發 0.5 懲罰係數大幅下降。
3. **禁語與 Schema 修正迴圈測試**：模擬 LLM 第一次輸出包含 `"保證上漲"` 字眼或缺少必填欄位，驗證 LangGraph 的 `validate_and_guardrail` 節點能自動攔截並觸發重試修正。

