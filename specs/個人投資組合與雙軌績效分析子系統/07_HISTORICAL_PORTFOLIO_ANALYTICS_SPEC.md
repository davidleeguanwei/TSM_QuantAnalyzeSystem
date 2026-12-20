# 07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC：實際歷史投資績效分析與歸因系統（v2.0 擴充版）

> **文件版本**：v2.0（對齊 `06_V2_ARCHITECTURE_AND_SPEC` 架構）  
> **適用範圍**：涵蓋個人真實歷史交易帳本管理（台/美股多幣別）、歷史交易日收盤價與匯率自動補齊、已實現損益（Realized PnL）與未實現損益（Unrealized PnL）精算、歷史 TWR（時間加權）與 XIRR（資金加權）雙軌歸因，以及歷史最大回撤與年度／月度績效熱力圖分析。

---

## 1. 專案需求規格（Requirements Specification）

### 1.1 核心商業與研究目標
解決傳統試算表「手動回溯歷史多檔持股收盤價極度繁瑣」以及「無法正確處理歷史不定期加減碼、領息、賣出實現損益」的痛點，建立一套**精準記帳、零計算誤差、完整還原歷史投資軌跡**的績效分析子系統：
1. **真實歷史帳本與歷史行情自動補齊**：使用者只需登錄或匯入真實歷史交易（日期、買賣股數、出入金、領息），若未填寫成交單價或當日匯率，系統自動回溯抓取該歷史交易日的實際收盤價與 `USDTWD=X` 匯率進行精準對帳。
2. **歷史雙軌年化績效歸因（TWR vs. XIRR）**：
   - **歷史 TWR（基金淨值法）**：剔除歷史每次薪水轉入或提領的干擾，還原投資組合本身的真實選股與配置實力（可直接對標巴菲特與同期大盤指數）。
   - **歷史 XIRR（資金加權內部報酬率）**：精確計入每一筆歷史資金進出的日期與金額，算出個人口袋真實的複利賺錢速度。
3. **歷史損益結構與逐年／逐季表現拆解**：精確拆解「已實現價差損益」、「未實現帳面損益」、「累積實領現金股息」與「累積交易稅費摩擦」，並產出逐年度（Calendar Year）報酬對照表與歷史水下回撤曲線（Underwater Drawdown）。

### 1.2 功能性需求（Functional Requirements）
| 編號 | 需求模組 | 核心功能說明 | 對應實作檔案 |
| :--- | :--- | :--- | :--- |
| **FR-H01** | 真實歷史帳本管理 | 支援單筆歷史紀錄新增/編輯/刪除、CSV 券商對帳單批次匯入/匯出，持久化儲存於 `data/historical_ledger.json`。 | `services/portfolio_store.py` |
| **FR-H02** | 歷史交易日行情與匯率回溯 | 復用 `tw_fetcher.py` / `us_fetcher.py` 取得歷史交易日實際收盤價（未還原 `Close`，因歷史配息由真實 `DIVIDEND` 紀錄承擔）與 `USDTWD=X` 歷史匯率；遇休市自動往前取最近交易日。 | `services/fx_fetcher.py`, `engines/portfolio_tracker.py` |
| **FR-H03** | 歷史事件重播與損益精算引擎 | 依時間軸逐筆重播真實歷史事件，採移動平均成本法（Moving Average Cost）計算每筆賣出的「已實現損益」、現有持倉「未實現損益」、每日帳戶總市值序列、TWR 單位淨值序列與 XIRR。 | `engines/portfolio_tracker.py` |
| **FR-H04** | 歷史績效歸因與同期大盤對照 | 計算歷史區間年化波動率、夏普比率、歷史最大回撤（MDD）與發生區間、逐年度報酬率（Yearly Returns），並疊加同期真實大盤指數（`SPY` / `0050.TW`）走勢作為參考基準。 | `engines/portfolio_tracker.py` |
| **FR-H05** | 既有持倉下鞅現況體檢（選用連動） | 針對帳本結算後「目前仍持有」的部位，支援一鍵送入既有的 `quant_filter.py` 與 `regime_filter.py` 檢視當前統計漂移與大盤體制狀態。 | `services/portfolio_ui.py` |
| **FR-H06** | 互動式歷史分析儀表板與報表匯出 | 在 Streamlit 新增「📊 歷史投資績效分析」獨立頁面，呈現 KPI 卡片、歷史淨值曲線、本金 vs 市值堆疊圖、水下回撤圖、逐年績效表與一鍵下載 `.md` / `.json`。 | `services/portfolio_ui.py`, `services/report_formatter.py`, `app.py` |

### 1.3 非功能性與會計防誤差硬性護欄（Accounting & Anti-Error Guardrails）
- **股息與拆股防重複計算護欄**：歷史持倉估值**必須**使用未還原收盤價（`Close`），因為實際領到的現金股息或股票股利皆已作為獨立事件登錄於歷史帳本中，嚴禁混用 `Adjusted Close` 造成股息重複計算。
- **移動平均成本法（Moving Average Cost）一致性**：賣出部分持股時，依賣出當下的移動平均單位成本精算已實現損益，並扣除實際手續費與證交稅；買入時將買進手續費計入持倉成本。
- **歷史數據缺漏與異常防呆**：若登錄賣出股數大於當下實際持有股數，或現金餘額不足且未勾選融資，系統必須即時拋出明確的帳務檢核警告（Validation Error），防止歷史帳本出現幽靈負庫存。
- **關注點分離**：所有數值求解（`scipy.optimize.brentq` 計算 XIRR）、淨值切段連乘與成本結算集中於 `engines/portfolio_tracker.py`，UI 層僅負責視覺化呈現。

---

## 2. 系統架構圖（System Architecture）

```mermaid
flowchart TD
    subgraph UI ["互動介面與報表層 (Presentation & Export)"]
        APP["Streamlit 主入口<br/>app.py (新增歷史績效分頁)"]
        PUI["歷史投資績效儀表板 UI<br/>services/portfolio_ui.py"]
        RPT["報表格式化器<br/>services/report_formatter.py"]
    end

    subgraph L1 ["Layer 1: 歷史帳本與行情回溯層 (services/)"]
        STORE["歷史帳本持久化與 CSV 引擎<br/>services/portfolio_store.py<br/>(data/historical_ledger.json)"]
        TW["台股歷史行情擷取器<br/>tw_fetcher.py (歷史 Close)"]
        US["美股歷史行情擷取器<br/>us_fetcher.py (歷史 Close)"]
        FX["歷史匯率擷取器<br/>services/fx_fetcher.py (USDTWD=X)"]
    end

    subgraph L2 ["Layer 2: 歷史事件重播與績效歸因引擎 (engines/)"]
        PT["歷史帳本重播與績效歸因引擎<br/>engines/portfolio_tracker.py<br/>(移動平均成本 / TWR 淨值法 / XIRR / 逐年報酬 / MDD)"]
    end

    subgraph L3 ["Layer 3: v2.0 既有量化風控連動 (engines/)"]
        QF["雙軌下鞅量化引擎<br/>quant_filter.py"]
        RF["大盤體制濾網<br/>regime_filter.py"]
    end

    APP --> PUI
    PUI <--> STORE
    PUI --> PT
    PT --> TW & US & FX
    PUI -.->|"一鍵檢視目前持倉漂移"| QF & RF
    PT --> RPT
    RPT --> PUI
```

---

## 3. 使用案例圖（Use Case Diagram）

```mermaid
flowchart LR
    User(("投資人<br/>(使用者)"))
    ExtAPI[("外部歷史行情源<br/>yfinance / FinMind")]

    subgraph HistPortfolioSys ["實際歷史投資績效分析與歸因系統"]
        UC_H1(["UC-H01: 登錄或匯入真實歷史交易紀錄<br/>(自動回溯補齊歷史收盤價與匯率)"])
        UC_H2(["UC-H02: 檢視歷史雙軌年化績效<br/>(TWR 選股實力 vs XIRR 口袋真實報酬)"])
        UC_H3(["UC-H03: 拆解歷史損益結構與逐年報酬<br/>(已實現/未實現損益、股息、MDD 區間)"])
        UC_H4(["UC-H04: 一鍵檢視現有持股下鞅狀態<br/>(串接 v2.0 Quant & Regime 引擎)"])
        UC_H5(["UC-H05: 匯出完整歷史績效結算報告<br/>(Markdown / JSON 下載)"])
    end

    User --> UC_H1
    User --> UC_H2
    User --> UC_H3
    User --> UC_H4
    User --> UC_H5

    UC_H1 --> ExtAPI
    UC_H2 -.->|"include"| UC_H3
    UC_H2 -.->|"include"| UC_H5
```

---

## 4. 類別圖（Class Diagram）

```mermaid
classDiagram
    class HistoricalLedgerEvent {
        +str event_id
        +str date
        +EventType event_type
        +Optional~str~ ticker
        +Optional~MarketType~ market
        +float shares
        +float price
        +float cash_amount
        +float fee
        +float tax
        +CurrencyType currency
        +float fx_rate_to_twd
        +Optional~str~ note
    }

    class AssetPositionSummary {
        +str ticker
        +str name
        +MarketType market
        +CurrencyType currency
        +float current_shares
        +float avg_cost_local
        +float latest_price_local
        +float market_value_twd
        +float unrealized_pnl_twd
        +float unrealized_pnl_pct
        +float realized_pnl_twd
        +float total_dividends_twd
        +float weight_pct
    }

    class HistoricalNavPoint {
        +str date
        +float pre_flow_value_twd
        +float external_cash_flow_twd
        +float post_flow_value_twd
        +float unit_nav
        +float benchmark_nav
        +float drawdown_pct
        +float cumulative_net_principal_twd
        +float cash_balance_twd
    }

    class AnnualPerformanceRow {
        +int year
        +float start_nav
        +float end_nav
        +float annual_twr_pct
        +float benchmark_annual_pct
        +float excess_return_pct
        +float net_contribution_twd
        +float year_end_value_twd
    }

    class HistoricalPortfolioReport {
        +str first_event_date
        +str as_of_date
        +int total_days
        +float total_years
        +float current_total_value_twd
        +float current_cash_twd
        +float cumulative_net_principal_twd
        +float realized_pnl_twd
        +float unrealized_pnl_twd
        +float total_dividends_twd
        +float total_fees_and_taxes_twd
        +float net_total_pnl_twd
        +float total_return_pct
        +float twr_annualized
        +Optional~float~ xirr_annualized
        +float benchmark_twr_annualized
        +float portfolio_volatility_ann
        +float portfolio_sharpe
        +float portfolio_max_drawdown
        +str max_drawdown_period
        +List~HistoricalNavPoint~ nav_series
        +List~AnnualPerformanceRow~ annual_breakdown
        +List~AssetPositionSummary~ asset_summaries
        +str attribution_diagnosis
    }

    HistoricalLedgerEvent "1..*" ..> "1" HistoricalPortfolioReport : audited into
    HistoricalPortfolioReport "1" *-- "1..*" HistoricalNavPoint : tracks
    HistoricalPortfolioReport "1" *-- "1..*" AnnualPerformanceRow : summarizes
    HistoricalPortfolioReport "1" *-- "0..*" AssetPositionSummary : breaks down
```
---

## 5. 循序圖（Sequence Diagram）

```mermaid
sequenceDiagram
    autonumber
    actor User as 使用者 (portfolio_ui.py)
    participant Store as services/portfolio_store.py
    participant Engine as engines/portfolio_tracker.py
    participant Fetch as tw/us_fetcher + fx_fetcher
    participant V2 as quant_filter + regime_filter
    participant Rpt as services/report_formatter.py

    User->>Store: 登錄歷史事件 / 批次匯入券商對帳單 CSV
    alt 若歷史成交單價或當日匯率留空
        Store->>Fetch: 依交易日期回溯查詢最近交易日實際收盤價 (Close) 與 USDTWD=X
        Fetch-->>Store: 自動回填歷史收盤價、匯率與預設稅費
    end
    Store->>Store: 執行帳務防呆檢核（檢查無負庫存、日期合法性）
    Store-->>User: 寫入 data/historical_ledger.json
    User->>Engine: analyze_historical_portfolio(events, benchmark_ticker="VOO")
    Engine->>Fetch: 批次載入所有歷史持倉標的與基準指數自首筆交易日至今的日收盤價與匯率
    loop 依日曆時間軸逐日／逐事件重播 (Historical Replay)
        Engine->>Engine: 1. 計算資金進出前之實際總市值 (持股股數 × 當日收盤價 × 當日匯率 + 現金餘額)
        opt 若當日發生外部出入金 (DEPOSIT / WITHDRAW)
            Engine->>Engine: 2. 鎖定當下單位淨值 NAV = 操作前總市值 / 原總單位數
            Engine->>Engine: 3. 增減總單位數 += 外部現金流 / NAV
        end
        Engine->>Engine: 4. 依移動平均成本法更新持股均價、已實現損益與現金餘額
        Engine->>Engine: 5. 記錄當日淨值、水下回撤 (Drawdown) 與同期基準淨值
    end
    Engine->>Engine: 求解歷史 XIRR (scipy.optimize.brentq)、切分逐年度報酬表與統計指標
    Engine-->>User: 回傳 HistoricalPortfolioReport
    opt 使用者點擊「檢視現有持股下鞅狀態」
        User->>V2: 將 current_shares > 0 之標的送入 evaluate_batch()
        V2-->>User: 顯示現有持股之量化檢定與大盤體制狀態
    end
    User->>Rpt: generate_historical_portfolio_markdown_report(report)
    Rpt-->>User: 渲染完整歷史分析圖表與一鍵下載 .md / .json
```

---

## 6. 歷史績效與行為歸因診斷邏輯（TWR vs. XIRR 實戰判讀）

`portfolio_tracker.py` 完成歷史結算後，自動依據歷史數據輸出客觀歸因診斷 `attribution_diagnosis`：
```mermaid
flowchart TD
    START(["完成歷史 TWR 年化與 XIRR 年化結算"]) --> CHK_DAYS{"歷史帳本總天數 >= 30 天？"}
    CHK_DAYS -->|"否"| SHORT(["提示：歷史紀錄期間未滿 30 天，年化數據僅供參考"])
    CHK_DAYS -->|"是"| DIFF{"計算歷史擇時歸因差值<br/>(Timing Alpha = XIRR - TWR)"}
    DIFF -->|"Timing Alpha > +1.5%"| GOOD_TIMING(["✅ 歷史加減碼時機優異：口袋真實年化報酬 (XIRR) 顯著高於組合本身淨值成長 (TWR)，<br/>顯示過去在相對低檔區間投入了較高比例的資金"])
    DIFF -->|"Timing Alpha < -1.5%"| CHASE_HIGH(["⚠️ 歷史資金集中於高點：投資標的本身表現良好，<br/>但大額資金多在相對高位進場，拉低了整體資金加權報酬"])
    DIFF -->|"-1.5% <= Timing Alpha <= +1.5%"| NEUTRAL(["⚖️ 紀律型定期定額軌跡：歷史資金投入節奏平穩，<br/>個人口袋真實報酬與資產組合本身表現高度貼合"])
```
---

## 7. 新增與修改檔案清單（對齊 v2.0 目錄結構）

| 檔案路徑                                                                   | 所屬層級    | 核心職責                                                                                                                      |
| ---------------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------- |
| **`specs/個人投資組合與雙軌績效分析子系統/07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC.md`** | 規格層     | 本技術規格書                                                                                                                    |
| **`models/schemas.py`**                                                | 資料契約    | 新增 `HistoricalLedgerEvent`、`AssetPositionSummary`、`HistoricalNavPoint`、`AnnualPerformanceRow`、`HistoricalPortfolioReport` |
| **`services/fx_fetcher.py`**                                           | Layer 1 | 歷史與即時 `USDTWD=X` 匯率擷取器（整合 `.cache/market_data/` 本地快取）                                                                     |
| **`services/portfolio_store.py`**                                      | Layer 1 | 歷史帳本 CRUD、負庫存防呆驗證、台美股稅費計算器、CSV 批次匯入匯出                                                                                     |
| **`engines/portfolio_tracker.py`**                                     | Layer 2 | 歷史事件重播、移動平均成本與已實現/未實現損益精算、TWR 淨值法、`brentq` XIRR 求解、逐年度報酬與水下回撤計算                                                           |
| **`services/portfolio_ui.py`**                                         | 介面層     | Streamlit「📊 歷史投資績效分析」分頁 UI（KPI 卡片、歷史淨值曲線、本金 vs 市值圖、水下回撤圖、逐年績效表、個股損益明細表）                                                  |
| **`services/report_formatter.py`**                                     | 報表層     | 新增 `generate_historical_portfolio_markdown_report()` 匯出完整歷史結算 Markdown / JSON 報告                                          |
| **`app.py`**                                                           | 入口層     | 在頂部或側邊欄導覽新增「📊 歷史投資績效分析」獨立頁面切換                                                                                            |
| **`tests/test_portfolio_tracker.py`**                                  | 測試層     | Pytest 單元測試（驗證歷史不定期 DCA、部分賣出實現損益、配息不重複計算、負庫存攔截與 XIRR 求解精度）                                                                |
