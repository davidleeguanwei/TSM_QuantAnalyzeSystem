# 00_SYSTEM_SPEC: Submartingale 雙市場（台/美股）量化與 AI 混合選股系統

## 1. 系統願景與核心目標 (System Vision & Scope)
本系統旨在自動化掃描**台股（TWSE/TPEx）**與**美股（NYSE/NASDAQ）**標的，結合「計量統計檢定」與「LLM Agent 線上資訊集（\(\mathcal{F}_t\)）分析」，篩選出具備 **Submartingale（下鞅）** 特性——即在給定當前所有已知資訊下，未來條件期望價值大於現狀（\(E[S_{t+1} \mid \mathcal{F}_t] > S_t\)）且具備正向漂移（Positive Drift）的潛力標的。

### 核心原則 (Strict Guardrails)
1. **關注點分離 (Separation of Concerns)**：所有數學與統計運算（對數報酬、t 檢定、夏普比率）必須由 Python 量化引擎精確執行，**嚴禁**交由 LLM 估算。
2. **雙市場統一介面 (Unified Market Interface)**：台股與美股在資料擷取層之後，必須轉換為完全一致的標準化時間序列與基本面 Schema。
3. **投資合規性**：系統產出僅供量化研究輔助，所有 AI 推論報告必須保持客觀中立，嚴禁出現「保證獲利」、「必買」等詞彙。

---

## 2. 系統架構與資料流 (Architecture & Data Flow)

### 2.1 系統漏斗管線與資料流向 (Pipeline & Funnel Flow)
系統採用四階段漏斗流水線（Funnel Pipeline）設計，先透過零外部搜尋成本的量化引擎過濾標的，僅針對通過統計檢定的 Top N 候選股啟動線上新聞檢索與 AI 深度評估：

```mermaid
flowchart TD
    subgraph Stage1 ["Stage 1: 資料擷取層 (services/)"]
        TW["台股擷取器<br/>tw_fetcher.py (.TW/.TWO)"]
        US["美股擷取器<br/>us_fetcher.py"]
        Search["線上資訊集 F_t 檢索<br/>web_searcher.py (Tavily)"]
    end

    subgraph Stage2 ["Stage 2: 量化計算引擎 (engines/)"]
        Quant["Submartingale 統計檢定<br/>quant_filter.py (Log Return + 單尾 t 檢定)"]
        Funnel{"漏斗過濾器<br/>p < 0.05 & Top N?"}
    end

    subgraph Stage3 ["Stage 3: AI 評估大腦 (engines/)"]
        AI["Gemini 2.5 Pro 評估狀態機<br/>ai_evaluator.py (LangGraph)"]
        Score["綜合評分融合<br/>(量化50% + AI50% × 懲罰係數)"]
    end

    subgraph Stage4 ["Stage 4: 輸出與回測"]
        UI["Streamlit 互動儀表板 (app.py)"]
        Notify["Telegram / Line 每日推播 (notifier.py)"]
        Backtest["零前視偏差回測引擎 (backtester.py)"]
    end

    TW & US -->|"StockRawBundle (僅價格)"| Quant
    Quant -->|"QuantCheckResult"| Funnel
    Funnel -->|"否 (淘汰，0 搜尋成本)"| Drop([直接結束])
    Funnel -->|"是 (僅 Top N 候選股)"| Search
    Search -->|"補齊 news_snippets"| AI
    AI -->|"AgentEvaluationResult"| Score
    Score -->|"FinalStockReport"| UI & Notify
    Backtest -.->|"時間切片 & 盲測遮罩復用"| Quant & AI
```

### 2.2 AI Agent 狀態機與自我修正循序圖 (LangGraph Sequence)
`ai_evaluator.py` 透過以下狀態機確保每次 LLM 輸出皆嚴格符合 Pydantic Schema 與投資合規準則，並在回測模式下自動啟動盲測遮罩：

```mermaid
sequenceDiagram
    autonumber
    participant P as Pipeline / Backtester
    participant C as prepare_context
    participant L as llm_reasoning_node<br/>(Gemini 2.5 Pro)
    participant V as validate_and_guardrail

    P->>C: 傳入 QuantCheckResult + news_snippets
    Note over C: 若為回測模式，執行代號與年份匿名化遮罩
    C->>L: 注入 Grounded 量化數據與資訊集 F_t Prompt
    
    loop 最多重試 3 次 (Self-Correction Loop)
        L-->>V: 回傳結構化 JSON 推論
        V->>V: 檢查 Pydantic Schema & 違規投資字眼
        alt 驗證失敗且 retry < 3
            V->>L: 回傳具體錯誤訊息要求修正
        else 驗證通過
            V-->>P: 輸出合法 AgentEvaluationResult
        end
    end

    Note over P: 若 verdict == "BROKEN"，套用 0.5 懲罰係數
```



---

## 3. 技術棧與環境規範 (Tech Stack & Constraints)
* **開發語言**：Python 3.11+
* **資料驗證 (Core Contract)**：`pydantic >= 2.6.0`（所有跨模組資料傳遞強制使用 Pydantic BaseModel）
* **量化計算**：`pandas`, `numpy`, `scipy` (`scipy.stats.ttest_1samp`), `statsmodels`
* **市場數據源**：`yfinance`（美股與台股備援）、`FinMind`（台股籌碼與三大法人數據）
* **線上搜尋引擎**：`tavily-python`（專為 LLM 優化的即時新聞與財報檢索）
* **AI Agent 與 LLM 抽象層**：`langgraph` + `litellm`（預設模型：`gemini/gemini-2.5-pro`，支援無縫切換 `anthropic/claude-3-7-sonnet` 或 `openai/gpt-4o`）
* **前端介面**：`streamlit`

---

## 4. 全域資料契約 (Global Data Contracts - `models/schemas.py`)
Antigravity Agent 在實作任何模組前，必須先建立並嚴格遵守以下 Pydantic 模型：

```python
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from datetime import datetime

MarketType = Literal["TW", "US"]
VerdictType = Literal["STRONG", "MODERATE", "WEAK", "BROKEN"]

class PricePoint(BaseModel):
    date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float  # 必須使用還原權息收盤價 (Adjusted Close)
    volume: int

class StockRawBundle(BaseModel):
    """Stage 1 輸出：單一標的的原始行情與即時資訊集 F_t"""
    ticker: str = Field(..., description="標準化代號，如 '2330.TW' 或 'NVDA'")
    name: str
    market: MarketType
    prices: List[PricePoint] = Field(..., min_length=60, description="至少需 60 個交易日數據")
    news_snippets: List[str] = Field(default_factory=list, description="近 30 天線上搜尋到的新聞與財報摘要")
    fetched_at: datetime = Field(default_factory=datetime.utcnow)

class QuantCheckResult(BaseModel):
    """Stage 2 輸出：量化 Submartingale 統計檢定結果"""
    ticker: str
    market: MarketType
    sample_days: int
    annualized_log_return: float = Field(..., description="年化對數報酬率 (消除波動率拖累)")
    annualized_volatility: float = Field(..., description="年化波動率")
    t_statistic: float = Field(..., description="日對數報酬率單尾 t 檢定統計量")
    p_value: float = Field(..., description="單尾檢定 p-value (H1: mu > 0)")
    sharpe_ratio: float
    max_drawdown: float = Field(..., description="區間最大回撤 (負值表示，如 -0.15)")
    is_statistically_submartingale: bool = Field(..., description="是否通過量化初篩 (p_value < 0.05 且 CAGR > 0)")
    quant_score: float = Field(..., ge=0.0, le=100.0, description="量化綜合分數 (0-100)")

class AgentEvaluationResult(BaseModel):
    """Stage 3 輸出：AI Agent 針對資訊集 F_t 的基本面延續性評估"""
    ticker: str
    drift_continuation_score: int = Field(..., ge=1, le=10, description="未來 6 個月正向漂移延續信心 (1-10)")
    fundamental_catalysts: List[str] = Field(..., description="支撐期望值向上的具體基本面催化劑")
    structural_risks: List[str] = Field(..., description="可能破壞 Submartingale 結構的潛在風險")
    submartingale_verdict: VerdictType
    reasoning_summary: str = Field(..., max_length=300, description="簡明邏輯推演摘要")

class FinalStockReport(BaseModel):
    """Stage 4 輸出：最終整合報告"""
    ticker: str
    name: str
    market: MarketType
    quant: QuantCheckResult
    ai_eval: AgentEvaluationResult
    final_composite_score: float = Field(..., ge=0.0, le=100.0, description="量化(50%) + AI評估(50%) 綜合得分")
```

---

## 5. 專案目錄結構規範 (Directory Structure)
```text
submartingale_screener/
├── .env.example                 # API Keys 範本 (GEMINI_API_KEY, TAVILY_API_KEY, FINMIND_TOKEN)
├── requirements.txt
├── specs/                       # 系統規格書
│   ├── 00_SYSTEM_SPEC.md        # 本文件
│   ├── 01_DATA_INGESTION.md
│   ├── 02_QUANT_ENGINE.md
│   ├── 03_AI_AGENT_EVAL.md
│   └── 04_DASHBOARD_ALERT.md
├── models/
│   └── schemas.py               # 全域 Pydantic 資料契約
├── services/
│   ├── tw_fetcher.py            # 台股數據擷取
│   ├── us_fetcher.py            # 美股數據擷取
│   └── web_searcher.py          # Tavily 線上資訊集 F_t 檢索
├── engines/
│   ├── quant_filter.py          # Submartingale 統計檢定與評分
│   └── ai_evaluator.py          # LLM Agent 推論引擎
├── app.py                       # Streamlit 儀表板入口
└── tests/                       # Pytest 單元測試目錄
```

---

## 6. 關鍵業務規則與邊界條件 (Business Rules & Edge Cases)
1. **還原權息強制要求**：台股除權息頻繁，計算對數報酬率時**必須**使用還原權息收盤價（Adjusted Close），否則除息當日會被誤判為價格暴跌，嚴重扭曲 $t$-statistic。
2. **搜尋關鍵字在地化**：當 `market == "TW"` 時，Tavily 搜尋查詢必須自動帶入「中文公司名稱 + 代號 + 財報/法說會/營收」；當 `market == "US"` 時，使用「英文 Ticker + Company Name + earnings/guidance/catalyst」。
3. **LLM 容錯與結構化保證**：`ai_evaluator.py` 必須啟用 Structured Outputs（或 Pydantic Parser 自動重試機制，最多重試 3 次），確保回傳絕對符合 `AgentEvaluationResult` 格式。
4. **環境變數管理**：所有金鑰透過 `pydantic-settings` 從 `.env` 讀取，嚴禁硬編碼（Hardcode）在程式碼中。
