# 06_V2_ARCHITECTURE_AND_SPEC：下鞅 / TSMOM 雙軌量化分析系統（v2.0 升級版）需求規格與架構設計書

> **文件版本**：v2.0（Phase 4 重構完成版）  
> **適用範圍**：涵蓋雙軌（`ETF` 跨資產趨勢擇時 ＋ `STOCK` 個股多尺度動能）資料清洗、量化統計檢定、大盤體制風控、防作弊日曆時間 Walk-Forward 回測驗證，以及詳細客觀分析報表輸出。

---

## 1. 專案需求規格（Requirements Specification）

### 1.1 核心商業與研究目標
本系統不追求「預測單一股票 100% 必漲」，而是建立一套**無前視偏差、無倖存者偏差、納入真實交易摩擦**的客觀計量檢定與驗證系統，達成三大目標：
1. **軌道 A（ETF 趨勢體制擇時與波動率倉位管理）**：貼近 Moskowitz, Ooi & Pedersen (2012) *Time Series Momentum* 實證邊界，辨識跨資產 ETF 的多尺度正向漂移，並透過大盤體制與波動率縮放控制熊市左尾回撤（MDD）。
2. **軌道 B（個股多尺度動能＋下行風控選股）**：排除個股近 1 個月短期反轉雜訊（12-1M / 6-1M）、過濾低流動性與下行崩盤加速標的，篩選出統計顯著具備正向超額漂移的分散候選組合。
3. **透明客觀的決策與驗證報表**：無論掃描或回測，系統皆須完整呈現「通過與淘汰的具體計量證據」，提供網頁表格、互動圖表與一鍵匯出 Markdown / JSON 報表，供使用者獨立客觀判斷。

### 1.2 功能性需求（Functional Requirements）
| 編號 | 需求模組 | 核心功能說明 | 對應實作檔案 |
| :--- | :--- | :--- | :--- |
| **FR-01** | 雙市場資料擷取與清洗 | 取得台/美股還原權息 OHLCV、計算近 20 日均成交金額（ADV）、標記台股 ±10% 漲跌停鎖死日。 | `services/tw_fetcher.py`, `services/us_fetcher.py`, `services/data_cleaner.py` |
| **FR-02** | 雙軌下鞅量化引擎 | 計算超額對數報酬、EWMA 事前波動率、Newey-West HAC 單尾 $t$ 檢定、BH-FDR 校正、多尺度 TSM $Z$ 分數、趨勢 $R^2$、非對稱下行波動比與去共線性評分。 | `engines/quant_filter.py` |
| **FR-03** | 大盤體制與波動率倉位管理 | 嚴格以 $\le T_0$ 基準指數（`SPY` / `0050.TW`）判定 `BULL` / `SIDEWAYS` / `BEAR`，並依事前波動率倒數分配無槓桿單檔權重。 | `engines/regime_filter.py` |
| **FR-04** | 防作弊 Walk-Forward 驗證 | $T_0$ 收盤訊號 $\rightarrow$ $T_0+1$ 開盤進場 $\rightarrow$ $T_1$ 開盤出場（漲跌停順延），採無重疊日曆時間梯次組合，輸出 IS/OOS 切分、HAC 顯著性檢定與體制拆解。 | `engines/strict_walk_forward_backtest.py` |
| **FR-05** | 實盤 AI 資訊集輔助審計 | 僅用於「即時掃描」前瞻輔助檢視近 30 天新聞與 Point-in-Time 基本面，**嚴格不參與**歷史 Walk-Forward 績效歸因。 | `engines/ai_evaluator.py`, `services/fundamental_fetcher.py` |
| **FR-06** | 客觀詳細報表與儀表板 | 在 Streamlit 頁面呈現體制卡片、全標的指標與逐檔判定理由、Walk-Forward 淨值/曝險圖表，並支援一鍵下載 `.md` / `.json`。 | `app.py`, `services/wf_dashboard_ui.py`, `services/report_formatter.py`, `runner.py` |

### 1.3 非功能性與防作弊硬性護欄（Non-Functional & Anti-Cheat Guardrails）
- **零前視偏差（Zero Look-Ahead）**：所有歷史切片嚴格限制 `date <= T0`；未標註日期的歷史新聞一律丟棄；歷史 P/E 百分位禁止拿未來 `ttm_eps_t0` 回填。
- **單位一致（Split Consistency）**：SEC 原始申報 EPS 自動依歷史拆股紀錄還原，防止與還原股價相除產生 10 倍本益比失真。
- **真實市場摩擦（Realistic Friction）**：台股計入手續費 0.1425% × 2 ＋ 證交稅（個股 0.30% / ETF 0.10%）＋ 滑價；美股計入雙邊滑價。
- **反倖存者偏差測試池**：內建納入弱勢／景氣循環對照股的平衡名單（`us_balanced_watchlist.txt`、`tw_balanced_watchlist.txt`）與跨資產 ETF 名單。

---

## 2. 系統架構圖（System Architecture）

```mermaid
flowchart TD
    subgraph UI_CLI ["互動介面與排程入口 (Presentation & CLI)"]
        APP["Streamlit 儀表板<br/>app.py + services/wf_dashboard_ui.py"]
        CLI["命令列批次回測/掃描<br/>runner.py"]
        RPT["Markdown / JSON 報表生成器<br/>services/report_formatter.py"]
    end

    subgraph L1 ["Layer 1: 資料擷取與清洗層 (services/)"]
        TW["台股擷取器<br/>tw_fetcher.py (yfinance / FinMind)"]
        US["美股擷取器<br/>us_fetcher.py (yfinance)"]
        CLEAN["資料清洗與微結構標記<br/>data_cleaner.py (ADV / 漲跌停鎖死)"]
        FUND["零前視基本面與拆股還原<br/>fundamental_fetcher.py (SEC EDGAR)"]
        CACHE["本地 JSON 快取<br/>.cache/market_data/"]
    end

    subgraph L2 ["Layer 2: 特徵與下鞅判定層 (engines/)"]
        QF["雙軌量化檢定引擎<br/>quant_filter.py<br/>(EWMA Vol / Multi-Scale TSM / HAC t / FDR)"]
    end

    subgraph L3 ["Layer 3: 風控與體制濾網層 (engines/)"]
        RF["大盤體制與波動率倉位管理<br/>regime_filter.py<br/>(BULL / SIDEWAYS / BEAR + 風險預算)"]
    end

    subgraph L4 ["Layer 4: 嚴格驗證與實盤輔助層 (engines/ & services/)"]
        WF["防作弊 Walk-Forward 回測引擎<br/>strict_walk_forward_backtest.py<br/>(T+1 開盤成交 / 梯次組合 / IS-OOS / 體制拆解)"]
        PIPE["實盤漏斗管線<br/>services/pipeline.py"]
        AI["實盤 AI 資訊集審計 (Live-Only)<br/>ai_evaluator.py (LangGraph)"]
    end

    APP & CLI --> PIPE
    APP & CLI --> WF
    PIPE --> TW & US
    WF --> TW & US
    TW & US <--> CACHE
    TW & US --> CLEAN
    CLEAN --> QF
    CLEAN --> RF
    QF --> RF
    RF --> WF
    RF --> PIPE
    PIPE -->|"僅通過初篩 Top N (實盤模式)"| FUND & AI
    PIPE --> RPT
    WF --> RPT
    RPT --> APP & CLI
```

---

## 3. 使用案例圖（Use Case Diagram）

```mermaid
flowchart LR
    User(("投資研究員<br/>(使用者)"))
    Cron(("自動化排程<br/>(CLI / Cron)"))
    ExtData[("外部資料源<br/>yfinance / FinMind / SEC / Tavily / Gemini")]

    subgraph System ["下鞅 / TSMOM 雙軌量化分析系統 (v2.0)"]
        UC1(["UC-01: 執行即時雙軌掃描<br/>(STOCK 12-1M 或 ETF 3/6/12M)"])
        UC2(["UC-02: 檢視大盤體制與風險預算<br/>(BULL / SIDEWAYS / BEAR)"])
        UC3(["UC-03: 檢閱逐檔客觀合格判定理由<br/>(通過與淘汰全透明)"])
        UC4(["UC-04: 執行防作弊 Walk-Forward 驗證<br/>(IS/OOS + 體制拆解 + 摩擦成本)"])
        UC5(["UC-05: 實盤 AI 基本面與新聞防雷審計<br/>(Live-Only，不參與回測)"])
        UC6(["UC-06: 匯出完整分析報表<br/>(Markdown / JSON 下載)"])
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC6
    Cron --> UC1
    Cron --> UC4
    Cron --> UC6

    UC1 -.->|"include"| UC2
    UC1 -.->|"include"| UC3
    UC1 -.->|"extend (僅實盤 Top N)"| UC5
    UC1 -.->|"include"| UC6
    UC4 -.->|"include"| UC2
    UC4 -.->|"include"| UC6

    UC1 --> ExtData
    UC4 --> ExtData
    UC5 --> ExtData
```

---

## 4. 類別圖（Class Diagram）

以下呈現重構後核心資料契約與引擎組態之間的精確類別關聯：

```mermaid
classDiagram
    class StockRawBundle {
        +str ticker
        +str name
        +MarketType market
        +List~PricePoint~ prices
        +List~str~ news_snippets
        +Optional~PointInTimeFundamentals~ fundamentals
        +datetime fetched_at
    }

    class PricePoint {
        +str date
        +float open
        +float high
        +float low
        +float close
        +int volume
    }

    class CleanedPriceBar {
        +str date
        +float open
        +float high
        +float low
        +float close
        +int volume
        +float dollar_volume
        +bool is_limit_up_locked
        +bool is_limit_down_locked
    }

    class QuantConfig {
        +AssetModeType asset_mode
        +float significance_level
        +float ewma_center_of_mass
        +float min_tsm_z
        +float min_annualized_excess_return
        +float max_allowed_drawdown
        +float max_downside_vol_spike_ratio
        +float target_annual_vol
        +float max_single_weight
        +bool enforce_liquidity_guard
        +bool enforce_fdr
    }

    class QuantCheckResult {
        +str ticker
        +MarketType market
        +AssetModeType asset_mode
        +float annualized_log_return
        +float annualized_volatility
        +Optional~float~ ewma_volatility
        +float t_statistic
        +float p_value
        +Optional~float~ hac_t_statistic
        +Optional~float~ hac_p_value
        +Optional~float~ fdr_q_value
        +float sharpe_ratio
        +float max_drawdown
        +Optional~float~ tsm_z_score
        +Optional~float~ mom_12_1m
        +Optional~float~ mom_6_1m
        +Optional~float~ trend_r_squared
        +Optional~float~ downside_vol_spike_ratio
        +Optional~float~ adv_20d
        +Optional~float~ target_vol_weight
        +Optional~RegimeType~ market_regime
        +bool is_statistically_submartingale
        +float quant_score
        +List~str~ rejection_reasons
        +str judgment_summary
    }

    class MarketRegimeState {
        +str as_of_date
        +MarketType market
        +str benchmark_ticker
        +RegimeType regime
        +float risk_multiplier
        +float close_vs_ma200_pct
        +float excess_mom_12m
        +float vol_20d_ann
        +str explanation
    }

    class WalkForwardConfig {
        +MarketType market
        +AssetModeType asset_mode
        +int lookback_trading_days
        +int rebalance_step_days
        +int holding_days
        +float is_split_ratio
        +bool use_regime_filter
        +bool enforce_liquidity_guard
        +bool enforce_fdr
        +Optional~FrictionConfig~ friction
    }

    class FrictionConfig {
        +float commission_rate
        +float commission_discount
        +float sell_tax_rate
        +float slippage_rate
        +entry_cost_rate() float
        +exit_cost_rate() float
    }

    class WalkForwardReport {
        +MarketType market
        +AssetModeType asset_mode
        +str benchmark_ticker
        +int universe_size
        +int rebalance_count
        +SegmentMetrics full_metrics
        +Optional~SegmentMetrics~ in_sample_metrics
        +Optional~SegmentMetrics~ out_of_sample_metrics
        +List~RegimeBreakdownRow~ regime_breakdown
        +List~TickerAttributionRow~ ticker_attribution
        +List~DailyEquityPoint~ equity_curve
        +List~WalkForwardTrade~ trades
        +str statistical_verdict
        +str executive_summary
    }

    class SegmentMetrics {
        +str segment_name
        +float net_cagr
        +float gross_cagr
        +float benchmark_cagr
        +float mean_excess_return_ann
        +float net_hac_t_stat
        +float net_hac_p_value
        +float excess_hac_t_stat
        +float excess_hac_p_value
        +float sharpe_ratio
        +float sortino_ratio
        +float max_drawdown
        +float trade_win_rate
        +float payoff_ratio
        +float avg_exposure
    }

    StockRawBundle "1" *-- "60..*" PricePoint : contains
    StockRawBundle ..> CleanedPriceBar : cleaned into
    QuantConfig ..> QuantCheckResult : configures
    MarketRegimeState ..> QuantCheckResult : annotates regime & budget
    WalkForwardConfig "1" *-- "0..1" FrictionConfig : uses
    WalkForwardConfig ..> WalkForwardReport : produces
    WalkForwardReport "1" *-- "1..3" SegmentMetrics : aggregates
```

---

## 5. 循序圖（Sequence Diagrams）

### 5.1 即時雙軌掃描與詳細報表產出流程
```mermaid
sequenceDiagram
    autonumber
    actor User as 使用者 (app.py / runner.py)
    participant Pipe as services/pipeline.py
    participant Fetch as tw/us_fetcher + data_cleaner
    participant Regime as engines/regime_filter.py
    participant Quant as engines/quant_filter.py
    participant AI as engines/ai_evaluator.py (Live-Only)
    participant Rpt as services/report_formatter.py

    User->>Pipe: 啟動掃描 (market, asset_mode, tickers, 濾網開關)
    Pipe->>Fetch: 批次抓取所有標的近 1 年還原權息 OHLCV (fetch_news=False)
    Fetch-->>Pipe: 回傳 StockRawBundle 清單
    Pipe->>Fetch: 抓取大盤基準指數 (SPY 或 0050.TW)
    Pipe->>Regime: classify_market_regime(benchmark_prices)
    Regime-->>Pipe: MarketRegimeState (BULL/SIDEWAYS/BEAR + 風險預算)
    Pipe->>Quant: evaluate_batch(bundles, QuantConfig, market_regime)
    Note over Quant: 計算超額報酬、EWMA Vol、HAC t/p、BH-FDR q、<br/>多尺度 TSM Z、趨勢 R²、下行波動比、ADV、判定說明
    Quant-->>Pipe: 全標的 QuantCheckResult 清單 (含通過與淘汰原因)
    alt 有通過嚴格量化檢定之標的
        Pipe->>AI: 僅對 Top N 補齊近 30 天新聞 + Point-in-Time 基本面並執行審計
        AI-->>Pipe: FinalStockReport 清單
    end
    Pipe-->>User: 回傳 quant_results, reports, regime_state
    User->>Rpt: generate_live_screening_markdown_report(...)
    Rpt-->>User: 頁面渲染完整表格、體制卡與可下載 Markdown 報表
```

### 5.2 防作弊日曆時間 Walk-Forward 回測驗證流程
```mermaid
sequenceDiagram
    autonumber
    actor User as 使用者 (wf_dashboard_ui.py / runner.py)
    participant WF as engines/strict_walk_forward_backtest.py
    participant Clean as services/data_cleaner.py
    participant Regime as engines/regime_filter.py
    participant Quant as engines/quant_filter.py

    User->>WF: run_strict_walk_forward_backtest(bundles, benchmark, WalkForwardConfig)
    WF->>Clean: clean_and_enrich_prices() 清洗所有標的與基準（標記台股漲跌停鎖死）
    loop 逐交易日推進 (idx = min_start_idx .. T_end)
        WF->>WF: 1. 檢查到期持倉 -> 以「當日開盤價」出場（若台股跌停鎖死則順延）並扣除賣出稅費滑價
        WF->>WF: 2. 執行昨日 T0 產生的待進場單 -> 以「當日開盤價」進場（若台股漲停鎖死最多順延 5 日）並扣除買進成本
        WF->>WF: 3. 記錄無重疊日曆時間單日淨報酬、毛報酬、基準報酬與當日曝險
        opt 若當日為再平衡日 T0 (每 21 交易日)
            WF->>Regime: 嚴格切片 benchmark <= T0 -> 判定當下體制與風險預算
            WF->>Quant: 嚴格切片所有標的 <= T0 -> evaluate_batch()
            WF->>Regime: allocate_vol_scaled_weights() 依 EWMA Vol 倒數與體制預算分配權重
            WF->>WF: 將進場委託放入待成交佇列（嚴格等 T0+1 開盤才成交）
        end
    end
    WF->>WF: 切分全期間 / 樣本內 (IS) / 樣本外 (OOS)，計算 Newey-West HAC t/p、Sharpe、MDD、體制拆解與標的歸因
    WF-->>User: 回傳 WalkForwardReport 與完整 Markdown / JSON 報表
```

---

## 6. 目前系統「判定合格（Pass / Fail）」的完整流程

一檔標的在 [quant_filter.py](file:///c:/Users/david/OneDrive/桌面/個人/AI_study/下鞅價值股分析系統/engines/quant_filter.py) 必須**連續通過 7 道嚴格計量關卡**，才會被判定為 `is_statistically_submartingale = True`（合格）；任何一關未過都會被記錄在 `rejection_reasons` 並寫入 `judgment_summary`：

```mermaid
flowchart TD
    START(["輸入單一標的近 1 年還原權息價格序列"]) --> G0{"第 0 關：資料完整性防呆<br/>收盤價皆 > 0 且波動率 > 0？"}
    G0 -->|"否"| FAIL(["❌ 淘汰：記錄具體淘汰原因"])
    G0 -->|"是"| G1{"第 1 關：實質超額漂移<br/>年化超額對數報酬 > 2.0%？<br/>(已扣除無風險利率 Rf)"}
    G1 -->|"否"| FAIL
    G1 -->|"是"| G2{"第 2 關：HAC 統計顯著性<br/>Newey-West 單尾 p-value < α (預設 0.05)？<br/>(修正序列相關與波動率群聚)"}
    G2 -->|"否"| FAIL
    G2 -->|"是"| G3{"第 3 關：多尺度動能共振<br/>ETF: 3M/6M/12M 標準化 Z > 0<br/>STOCK: 6-1M & 12-1M 標準化 Z > 0"}
    G3 -->|"否"| FAIL
    G3 -->|"是"| G4{"第 4 關：中期動能一致性<br/>ETF: 6M 超額動能 > 0<br/>STOCK: 6-1M 超額動能 > 0<br/>(防止前半段大漲、近半年見頂反轉)"}
    G4 -->|"否"| FAIL
    G4 -->|"是"| G5{"第 5 關：歷史下檔風控<br/>過去 1 年最大回撤 MDD > -35%？"}
    G5 -->|"否"| FAIL
    G5 -->|"是"| G6{"第 6 關：非對稱下行波動防禦<br/>近 20 日負報酬半標準差 / 全樣本 <= 1.6x？<br/>(只攔截崩盤加速，不誤殺利多跳空)"}
    G6 -->|"否"| FAIL
    G6 -->|"是"| G7{"第 7 關：可選進階濾網<br/>① 流動性濾網：近 20 日 ADV 達標<br/>(美股 >= $5M / 台股 >= NT$50M)<br/>② 多重檢定校正：BH-FDR q < α"}
    G7 -->|"否"| FAIL
    G7 -->|"是"| PASS(["✅ 量化合格 (is_statistically_submartingale = True)<br/>依 EWMA Vol 倒數 × 大盤體制風險預算分配權重"])
```

### 大盤體制對「實際可投入倉位」的最終裁決
即使個股或 ETF 通過上述 7 道關卡，進入組合配置時仍會受 [regime_filter.py](file:///c:/Users/david/OneDrive/桌面/個人/AI_study/下鞅價值股分析系統/engines/regime_filter.py) 的大盤體制約束：
- **`BULL`（多頭）**：基準收盤 $> \text{MA}_{200}$ 且 12M 超額動能 $> 0$ 且 20D 波動未過熱 $\Rightarrow$ 總風險預算 **100%**。
- **`SIDEWAYS`（盤整警戒）**：均線與動能分歧或波動率超標 $\Rightarrow$ 總風險預算縮減為 **50%**。
- **`BEAR`（空頭防禦）**：基準收盤 $< \text{MA}_{200}$ 且 12M 超額動能 $\le 0$ $\Rightarrow$ 總風險預算降至 **0%**（空手避險，防止動能崩盤與系統性回撤）。

---

## 7. 模組與檔案地圖總覽

| 檔案路徑 | 所屬層級 | 核心職責 |
| :--- | :---: | :--- |
| `models/schemas.py` | 資料契約 | 定義全系統 Pydantic Schema（`StockRawBundle`, `QuantCheckResult`, `FinalStockReport` 等） |
| `services/data_cleaner.py` | Layer 1 | 價格升冪清洗、20 日均成交額（ADV）流動性檢查、台股 ±10% 漲跌停鎖死偵測 |
| `services/fundamental_fetcher.py` | Layer 1 | 零前視 Point-in-Time 基本面（SEC EDGAR XBRL ＋ 拆股還原 EPS ＋ 無未來資料回填） |
| `engines/quant_filter.py` | Layer 2 | 雙軌下鞅量化引擎（EWMA Vol、Newey-West HAC、BH-FDR、多尺度 TSM Z、趨勢 $R^2$、下行波動比） |
| `engines/regime_filter.py` | Layer 3 | 大盤體制分類（`BULL`/`SIDEWAYS`/`BEAR`）與波動率目標化倉位權重配置 |
| `engines/strict_walk_forward_backtest.py` | Layer 4 | 防作弊日曆時間 Walk-Forward 驗證引擎、摩擦成本模擬、IS/OOS 檢定、體制拆解與報表生成 |
| `services/report_formatter.py` | 報表層 | 即時掃描全標的詳細 Markdown 報表生成器 |
| `services/wf_dashboard_ui.py` | 介面層 | Streamlit 雙軌 Walk-Forward 互動驗證分頁與即時報表渲染元件 |
| `app.py` / `runner.py` | 入口層 | Streamlit 網頁儀表板主入口與 CLI 自動化批次回測/掃描入口 |
