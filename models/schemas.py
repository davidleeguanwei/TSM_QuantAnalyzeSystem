"""Global Pydantic data contracts strictly following specs/00_SYSTEM_SPEC.md Section 4."""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

MarketType = Literal["TW", "US"]
AssetModeType = Literal["STOCK", "ETF"]
RegimeType = Literal["BULL", "SIDEWAYS", "BEAR"]
VerdictType = Literal["STRONG", "MODERATE", "NEUTRAL", "WEAK", "BROKEN"]
EventType = Literal["DEPOSIT", "WITHDRAW", "BUY", "SELL", "DIVIDEND", "INCOME", "STOCK_SPLIT"]
CurrencyType = Literal["TWD", "USD"]
SourceTierType = Literal[
    "TIER1_INSTITUTIONAL",
    "TIER2_FINANCIAL_MEDIA",
    "TIER2_OPINION_BLOG",
    "UNKNOWN",
]
ContentType = Literal["OBJECTIVE_FACT", "SUBJECTIVE_OPINION", "MIXED"]


class PricePoint(BaseModel):
    date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float  # 必須使用還原權息收盤價 (Adjusted Close)
    volume: int


class PointInTimeFundamentals(BaseModel):
    """零前視偏差基本面、估值安全邊際與防追高快照 (Point-in-Time Fundamentals)"""

    # 支柱一：基本面造血品質 (權重 35%)
    latest_revenue_yoy: Optional[float] = Field(
        default=None,
        description="最新已公告季報營收年增率 (例如 0.25 代表 +25%)",
    )
    revenue_acceleration: Optional[float] = Field(
        default=None,
        description="最新季營收 YoY 減前一季營收 YoY（衡量成長加速或減速）",
    )
    free_cash_flow_ttm: Optional[float] = Field(
        default=None,
        description="近四季累計自由現金流 (TTM FCF)",
    )
    fcf_margin: Optional[float] = Field(
        default=None,
        description="自由現金流利潤率 = FCF / 營收",
    )
    fcf_is_positive_and_growing: Optional[bool] = Field(
        default=None,
        description="自由現金流是否為正且較去年同期成長",
    )
    gross_margin: Optional[float] = Field(
        default=None,
        description="最新已公告季報毛利率 = Gross Profit / Total Revenue",
    )
    gross_margin_yoy_change: Optional[float] = Field(
        default=None,
        description="最新季毛利率減去年同期毛利率（正值為擴張、負值為毛利率惡化警訊）",
    )
    operating_margin: Optional[float] = Field(
        default=None,
        description="最新已公告季報營業利益率 = Operating Income / Total Revenue",
    )
    roe_ttm: Optional[float] = Field(
        default=None,
        description="近四季累計淨利 / 最新已公告股東權益 (TTM ROE)",
    )
    debt_to_equity: Optional[float] = Field(
        default=None,
        description="最新已公告總負債 (Total Debt) / 股東權益 (Debt-to-Equity 槓桿防雷指標)",
    )
    interest_coverage: Optional[float] = Field(
        default=None,
        description="近四季營業利益 (EBIT) / 利息支出 (利息保障倍數，<3x 具償債壓力警訊)",
    )

    # 支柱二：前瞻預期差 (權重 30%)
    earnings_surprise_pct: Optional[float] = Field(
        default=None,
        description="最近一次已公告財報的 EPS 實際值 vs. 預估值驚奇幅度 (%)",
    )

    # 支柱三：估值安全邊際 (權重 20%)
    ttm_pe_at_t0: Optional[float] = Field(
        default=None,
        description="T0 收盤價 / <=T0 已公告之近四季累計 EPS",
    )
    pe_1y_percentile: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="ttm_pe_at_t0 在過去 1 年自身 TTM P/E 序列中的歷史百分位 (0.0~100.0)",
    )

    # 支柱四：籌碼擁擠與乖離度 (權重 15%)
    ma200_extension_pct: Optional[float] = Field(
        default=None,
        description="T0 收盤價相對於 200 日均線的乖離率 (Close_T0 - MA200) / MA200",
    )
    insider_net_sell_90d_flag: Optional[bool] = Field(
        default=None,
        description="T0 前 90 天內內部人是否出現顯著淨賣出訊號",
    )


class PillarScoreBreakdown(BaseModel):
    """四大支柱加權得分拆解 (各支柱 0~100 分)"""

    fundamental_quality_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    expectation_news_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    valuation_margin_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    crowding_extension_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    weighted_ai_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class StockRawBundle(BaseModel):
    """Stage 1 輸出：單一標的的原始行情與即時資訊集 F_t"""

    ticker: str = Field(..., description="標準化代號，如 '2330.TW' 或 'NVDA'")
    name: str
    market: MarketType
    prices: List[PricePoint] = Field(..., min_length=60, description="至少需 60 個交易日數據")
    news_snippets: List[str] = Field(
        default_factory=list,
        description="近 30 天線上搜尋到的新聞與財報摘要",
    )
    fundamentals: Optional[PointInTimeFundamentals] = Field(
        default=None,
        description="零前視偏差基本面、估值與防追高快照",
    )
    fetched_at: datetime = Field(default_factory=datetime.utcnow)


class QuantCheckResult(BaseModel):
    """Stage 2 輸出：雙軌 Submartingale / TSMOM 量化統計檢定結果"""

    ticker: str
    market: MarketType
    asset_mode: AssetModeType = Field(default="STOCK", description="資產模式 (STOCK 或 ETF)")
    sample_days: int
    annualized_log_return: float = Field(..., description="年化對數報酬率 (消除波動率拖累)")
    annualized_volatility: float = Field(..., description="年化波動率 (樣本標準差)")
    ewma_volatility: Optional[float] = Field(
        default=None,
        description="MOP (2012) Eq.1 60日中心質量 EWMA 事前年化波動率",
    )
    t_statistic: float = Field(..., description="日超額對數報酬單尾檢定統計量 (HAC 穩健 t 值)")
    p_value: float = Field(..., description="單尾檢定 p-value (H1: mu_excess > 0)")
    hac_t_statistic: Optional[float] = Field(
        default=None,
        description="Newey-West HAC 調整後單尾 t 統計量",
    )
    hac_p_value: Optional[float] = Field(
        default=None,
        description="Newey-West HAC 調整後單尾 p-value",
    )
    fdr_q_value: Optional[float] = Field(
        default=None,
        description="批次 Benjamini-Hochberg FDR 多重檢定校正 q-value",
    )
    sharpe_ratio: float
    max_drawdown: float = Field(..., description="區間最大回撤 (負值表示，如 -0.15)")
    tsm_z_score: Optional[float] = Field(
        default=None,
        description="多時間尺度波動率標準化時間序列動能綜合 Z 分數",
    )
    mom_12_1m: Optional[float] = Field(
        default=None,
        description="12-1M 超額對數動能 (ETF 模式為 12M)",
    )
    mom_6_1m: Optional[float] = Field(
        default=None,
        description="6-1M 超額對數動能 (ETF 模式為 6M)",
    )
    trend_r_squared: Optional[float] = Field(
        default=None,
        description="對數價格趨勢線性回歸 R² (帶斜率正負號，範圍 -1.0 ~ 1.0)",
    )
    downside_vol_spike_ratio: Optional[float] = Field(
        default=None,
        description="非對稱下行波動率突增比 (近20日負報酬半標準差 / 全樣本負報酬半標準差)",
    )
    adv_20d: Optional[float] = Field(
        default=None,
        description="近 20 日平均成交金額 (流動性指標)",
    )
    target_vol_weight: Optional[float] = Field(
        default=None,
        description="波動率目標化建議單檔權重 min(w_max, sigma_target / sigma_ewma)",
    )
    market_regime: Optional[RegimeType] = Field(
        default=None,
        description="評估當下之大盤體制 (BULL / SIDEWAYS / BEAR)",
    )
    is_statistically_submartingale: bool = Field(
        ...,
        description="是否通過嚴格量化初篩 (多尺度正向漂移 + HAC 顯著 + 下行風控 + 流動性)",
    )
    quant_score: float = Field(..., ge=0.0, le=100.0, description="去共線性量化綜合分數 (0-100)")
    rejection_reasons: List[str] = Field(
        default_factory=list,
        description="未通過初篩的具體量化、流動性與體制防禦原因",
    )
    judgment_summary: str = Field(
        default="",
        description="客觀量化判定說明（完整列出通過或淘汰的計量證據）",
    )


class NewsAuditItem(BaseModel):
    """單篇新聞之文獻客觀度與情緒雜訊審計結果 (Fact vs. Opinion Triaging)"""

    title: str = Field(..., description="新聞標題")
    source_tier: SourceTierType = Field(
        default="UNKNOWN",
        description="依網域自動分級 (TIER1_INSTITUTIONAL / TIER2_OPINION_BLOG / UNKNOWN)",
    )
    content_type: ContentType = Field(
        ...,
        description="AI 判定的文獻性質 (OBJECTIVE_FACT / SUBJECTIVE_OPINION / MIXED)",
    )
    extracted_facts: List[str] = Field(
        default_factory=list,
        description="AI 從該文章中抽離出的純客觀事實（不含情緒形容詞）",
    )
    manipulation_or_bias_flag: bool = Field(
        default=False,
        description="是否包含標題黨、情緒煽動或無根據推測",
    )


class AgentEvaluationResult(BaseModel):
    """Stage 3 輸出：AI Agent 針對資訊集 F_t 的基本面延續性評估"""

    ticker: str
    news_audits: List[NewsAuditItem] = Field(
        default_factory=list,
        description="逐篇新聞文獻客觀度與客觀事實抽離審計結果",
    )
    drift_continuation_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="未來 6 個月正向漂移延續信心 (1-10)",
    )
    ai_drift_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="四大支柱權重平衡評估矩陣總分 (0-100)",
    )
    pillar_scores: Optional[PillarScoreBreakdown] = Field(
        default=None,
        description="四大支柱加權得分拆解",
    )
    fundamental_catalysts: List[str] = Field(..., description="支撐期望值向上的具體基本面催化劑")
    structural_risks: List[str] = Field(..., description="可能破壞 Submartingale 結構的潛在風險")
    submartingale_verdict: VerdictType
    reasoning_summary: str = Field(..., max_length=300, description="簡明邏輯推演摘要")


AIReport = AgentEvaluationResult


class FinalStockReport(BaseModel):
    """Stage 4 輸出：最終整合報告"""

    ticker: str
    name: str
    market: MarketType
    quant: QuantCheckResult
    ai_eval: AgentEvaluationResult
    fundamentals: Optional[PointInTimeFundamentals] = Field(
        default=None,
        description="零前視偏差基本面與防追高體檢快照",
    )
    final_composite_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="量化(50%) + AI評估(50%) 綜合得分",
    )


# ---------------------------------------------------------------------------
# Historical Portfolio Analytics & Attribution Schemas (07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC)
# ---------------------------------------------------------------------------


class HistoricalLedgerEvent(BaseModel):
    """單筆真實歷史交易、出入金或領息事件紀錄。"""

    event_id: str = Field(..., description="事件唯一識別碼 (UUID 或自訂字串)")
    date: str = Field(..., description="實際發生日期 YYYY-MM-DD")
    event_type: EventType = Field(
        ...,
        description="事件類型：DEPOSIT / WITHDRAW / BUY / SELL / DIVIDEND / STOCK_SPLIT",
    )
    ticker: Optional[str] = Field(
        default=None,
        description="標的代號 (如 '2330.TW' 或 'VOO')，純出入金可為 None",
    )
    name: Optional[str] = Field(
        default=None,
        description="標的名稱 (如 '台積電' 或 'Vanguard S&P 500 ETF')，純出入金可為 None",
    )
    market: Optional[MarketType] = Field(
        default=None,
        description="所屬市場 (TW / US)，純出入金可為 None",
    )
    shares: float = Field(default=0.0, ge=0.0, description="股數 (BUY/SELL/STOCK_SPLIT 拆股比例或配股數)")
    price: float = Field(default=0.0, ge=0.0, description="成交單價 (當地幣別，未還原實際價格)")
    cash_amount: float = Field(
        default=0.0,
        ge=0.0,
        description="現金金額 (當地幣別，用於 DEPOSIT / WITHDRAW / DIVIDEND)",
    )
    fee: float = Field(default=0.0, ge=0.0, description="手續費 (當地幣別)")
    tax: float = Field(default=0.0, ge=0.0, description="證交稅或股息預扣稅 (當地幣別)")
    currency: CurrencyType = Field(default="TWD", description="交易幣別 (TWD / USD)")
    fx_rate_to_twd: float = Field(
        default=1.0,
        gt=0.0,
        description="事件當日對新台幣匯率 (TWD=1.0；USD 為當日 USDTWD=X)",
    )
    note: Optional[str] = Field(default=None, description="備註說明")
    strategy_tag: Optional[str] = Field(
        default=None,
        description="策略分組標籤（例如：核心被動 DCA、主動下鞅策略；空白為未分類）",
    )


class AssetPositionSummary(BaseModel):
    """單一標的歷史累計與現有持倉損益明細（移動平均成本法）。"""

    ticker: str
    name: str
    market: MarketType
    currency: CurrencyType
    current_shares: float = Field(..., ge=0.0, description="目前持有股數")
    avg_cost_local: float = Field(..., ge=0.0, description="移動平均單位成本 (當地幣別，含買進手續費)")
    latest_price_local: float = Field(..., ge=0.0, description="最新交易日未還原收盤價 (當地幣別)")
    market_value_twd: float = Field(..., description="目前持倉市值 (新台幣)")
    unrealized_pnl_twd: float = Field(..., description="未實現帳面損益 (新台幣)")
    unrealized_pnl_pct: float = Field(..., description="未實現報酬率 (小數，如 0.15 = +15%)")
    realized_pnl_twd: float = Field(..., description="歷史累計已實現損益 (新台幣，已扣稅費)")
    total_dividends_twd: float = Field(..., description="歷史累計實領現金股息淨額 (新台幣)")
    weight_pct: float = Field(..., ge=0.0, description="佔目前總資產權重 (0.0~1.0)")


class HistoricalNavPoint(BaseModel):
    """歷史每日帳戶淨值、資金流、水下回撤與基準指數對照點。"""

    date: str
    pre_flow_value_twd: float = Field(..., description="當日外部出入金前之帳戶總市值 (新台幣)")
    external_cash_flow_twd: float = Field(..., description="當日外部淨出入金 (入金正、提領負，新台幣)")
    post_flow_value_twd: float = Field(..., description="當日結算後帳戶總市值 (新台幣)")
    unit_nav: float = Field(..., description="基金淨值法 TWR 單位淨值 (初始 = 1.0)")
    benchmark_nav: float = Field(..., description="同期大盤基準指數標準化淨值 (初始 = 1.0)")
    drawdown_pct: float = Field(..., le=0.0001, description="當日水下回撤比例 (負值或 0，如 -0.12)")
    cumulative_net_principal_twd: float = Field(..., description="截至當日累積外部淨投入本金 (新台幣)")
    cash_balance_twd: float = Field(..., description="當日帳戶現金餘額 (新台幣)")


class AnnualPerformanceRow(BaseModel):
    """逐年度 (Calendar Year) 歷史績效與大盤對照摘要列。"""

    year: int
    start_nav: float
    end_nav: float
    annual_twr_pct: float = Field(..., description="當年度時間加權報酬率 (小數)")
    benchmark_annual_pct: float = Field(..., description="同期大盤基準年度報酬率 (小數)")
    excess_return_pct: float = Field(..., description="當年度超額報酬 (annual_twr_pct - benchmark_annual_pct)")
    net_contribution_twd: float = Field(..., description="當年度外部淨投入金額 (新台幣)")
    year_end_value_twd: float = Field(..., description="年底帳戶總資產市值 (新台幣)")


class SplitMismatchAlert(BaseModel):
    """拆股／併股口徑不一致偵測警示（帳本為拆併股前口徑，而行情已為拆併股後口徑）。"""

    event_id: str
    date: str
    ticker: str
    name: str
    event_type: EventType
    recorded_shares: float
    recorded_price: float
    yf_close_on_date: float
    detected_split_ratio: float = Field(..., gt=0.0, description="累積拆併股乘數 (1拆4為 4.0；10併1為 0.1)")
    suggested_shares: float
    suggested_price: float
    split_dates: List[str] = Field(default_factory=list)
    explanation: str = ""


class HistoricalPortfolioReport(BaseModel):
    """實際歷史投資績效分析與歸因完整結算報告。"""

    first_event_date: str
    as_of_date: str
    total_days: int = Field(..., ge=0)
    total_years: float = Field(..., ge=0.0)
    current_total_value_twd: float
    current_cash_twd: float
    cumulative_net_principal_twd: float
    realized_pnl_twd: float
    unrealized_pnl_twd: float
    total_dividends_twd: float
    total_fees_and_taxes_twd: float
    net_total_pnl_twd: float
    total_return_pct: float
    twr_annualized: float
    xirr_annualized: Optional[float] = None
    benchmark_ticker: str = Field(default="VOO", description="對照基準標的代號")
    benchmark_twr_annualized: float = 0.0
    portfolio_volatility_ann: float = 0.0
    portfolio_sharpe: float = 0.0
    portfolio_max_drawdown: float = 0.0
    max_drawdown_period: str = "N/A"
    nav_series: List[HistoricalNavPoint] = Field(default_factory=list)
    annual_breakdown: List[AnnualPerformanceRow] = Field(default_factory=list)
    asset_summaries: List[AssetPositionSummary] = Field(default_factory=list)
    split_mismatch_alerts: List[SplitMismatchAlert] = Field(default_factory=list)
    attribution_diagnosis: str = ""
