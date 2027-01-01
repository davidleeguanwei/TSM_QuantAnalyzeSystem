"""Layer 4: Anti-Cheat Calendar-Time Walk-Forward Backtest & Statistical Verification Engine.

Design principles (zero look-ahead, zero curve-fitting):
1. Strict temporal slicing: signals at T0 use ONLY prices <= T0.
2. Realistic execution: T0 close signal -> T0+1 Open entry -> T1 Open exit,
   with Taiwan +/-10% limit-up/limit-down lock-day deferral.
3. Realistic market friction: commissions, Taiwan securities transaction tax
   (0.30% stocks / 0.10% ETFs), and one-way slippage.
4. Non-overlapping calendar-time tranched portfolio (Jegadeesh & Titman 1993 /
   Moskowitz, Ooi & Pedersen 2012): avoids overlapping-window t-stat inflation.
5. Full statistical test suite: Net Return & Excess Return Newey-West HAC t-stat,
   one-tailed p-value, Sharpe, Sortino, MDD, Payoff Ratio, IS/OOS split, and
   BULL / SIDEWAYS / BEAR market regime breakdown.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from engines.quant_filter import (
    QuantConfig,
    compute_newey_west_hac_ttest,
    evaluate_batch,
)
from engines.regime_filter import (
    DEFAULT_BENCHMARK_BY_MARKET,
    MarketRegimeState,
    RegimeConfig,
    allocate_vol_scaled_weights,
    classify_market_regime,
)
from models.schemas import AssetModeType, MarketType, PricePoint, RegimeType, StockRawBundle
from services.data_cleaner import CleanedPriceBar, clean_and_enrich_prices


DEFAULT_SWEEP_ETF_BY_MARKET: Dict[MarketType, str] = {
    "US": "SGOV",
    "TW": "00864B.TWO",
}


class FrictionConfig(BaseModel):
    """Market-specific realistic transaction cost and slippage assumptions."""

    commission_rate: float = Field(default=0.001425, ge=0.0, description="單邊手續費率")
    commission_discount: float = Field(default=1.0, gt=0.0, le=1.0, description="手續費折數 (1.0 為保守無折扣)")
    sell_tax_rate: float = Field(default=0.003, ge=0.0, description="賣出證交稅率 (台股個股 0.3%, ETF 0.1%)")
    slippage_rate: float = Field(default=0.001, ge=0.0, description="單邊滑價與買賣價差估計")

    @classmethod
    def for_market(cls, market: MarketType, asset_mode: AssetModeType) -> "FrictionConfig":
        if market == "TW":
            tax = 0.001 if asset_mode == "ETF" else 0.003
            slip = 0.0005 if asset_mode == "ETF" else 0.001
            return cls(
                commission_rate=0.001425,
                commission_discount=1.0,
                sell_tax_rate=tax,
                slippage_rate=slip,
            )
        # US market (zero retail commission, realistic spread/slippage)
        return cls(
            commission_rate=0.0,
            commission_discount=1.0,
            sell_tax_rate=0.0,
            slippage_rate=0.0005,
        )

    @property
    def entry_cost_rate(self) -> float:
        return self.commission_rate * self.commission_discount + self.slippage_rate

    @property
    def exit_cost_rate(self) -> float:
        return self.commission_rate * self.commission_discount + self.sell_tax_rate + self.slippage_rate


class WalkForwardConfig(BaseModel):
    """Configuration for strict calendar-time Walk-Forward verification."""

    market: MarketType
    asset_mode: AssetModeType = Field(default="STOCK")
    lookback_trading_days: int = Field(default=252, ge=60)
    rebalance_step_days: int = Field(default=21, ge=5, description="再平衡步長（預設 21 交易日 ≈ 1 個月）")
    holding_days: int = Field(default=21, ge=5, description="單一梯次持有期（預設 21 交易日 ≈ 1 個月）")
    is_split_ratio: float = Field(default=0.5, gt=0.1, lt=0.9, description="樣本內 (IS) 時間比例，其餘為樣本外 (OOS)")
    significance_level: float = Field(default=0.10, gt=0.0, lt=1.0)
    min_tsm_z: float = Field(default=0.0)
    max_single_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.13, gt=0.0)
    use_dynamic_rf: bool = Field(default=True, description="啟用 Point-in-Time 動態無風險利率")
    max_vol_normalized_drawdown: Optional[float] = Field(
        default=1.25,
        gt=0.0,
        description="波動度標準化最大回撤上限 (|MDD| / EWMA波動率 <= 1.25)",
    )
    use_regime_filter: bool = Field(default=True)
    enforce_liquidity_guard: bool = Field(default=True)
    enforce_fdr: bool = Field(default=False)
    cash_earns_rf: bool = Field(default=False, description="未投入現金是否計入無風險利率（預設 False 較保守）")
    idle_cash_sweep_etf: Optional[str] = Field(
        default="SGOV",
        description="閒置現金可調度停泊標的（預設 SGOV 短債國庫券；當期持股 >= 2 檔或 BEAR 空頭時將剩餘資金停泊領息，None 則不停泊）",
    )
    idle_sweep_min_holdings: int = Field(
        default=2,
        ge=0,
        description="觸發閒置現金停泊之最少主動持股檔數（預設 2 檔；BEAR 空頭防禦期不受此限）",
    )
    rollover_same_ticker: bool = Field(
        default=True,
        description="同標的到期續抱差額調倉：同一開盤日同標的續抱之重疊權重免重複扣買賣摩擦",
    )
    use_fundamental_composite_gate: bool = Field(
        default=False,
        description="選配：啟用 0 額度綜合分數門檻（量化 50% + 基本面 P1/P3/P4 50%，完全無 AI 干涉）",
    )
    fundamental_composite_threshold: float = Field(
        default=65.0,
        ge=0.0,
        le=100.0,
        description="0 額度綜合分數門檻值（預設 65.0）",
    )
    daily_staggered_entry: bool = Field(
        default=False,
        description="期內每日逐日分批進場（模擬實戰每日掃描）：每期內逐日檢視未買標的，達標即依單檔上限與當期剩餘預算分批於 T+1 開盤進場並實抱滿 H 日",
    )
    friction: Optional[FrictionConfig] = None
    regime_config: RegimeConfig = Field(default_factory=RegimeConfig)


class WalkForwardTrade(BaseModel):
    """Single realized trade executed with strict T+1 Open entry and T1 Open exit."""

    signal_date: str
    entry_date: str
    exit_date: str
    ticker: str
    name: str
    regime_at_signal: RegimeType
    weight_in_tranche: float
    entry_open: float
    exit_open: float
    gross_return: float
    net_return: float
    friction_cost: float
    quant_score: float
    hac_t_stat: float
    tsm_z_score: float
    ewma_volatility: float = 0.0
    entry_deferred_days: int = 0
    exit_deferred_days: int = 0


class SegmentMetrics(BaseModel):
    """Comprehensive statistical performance metrics for a time segment (Full / IS / OOS)."""

    segment_name: str
    start_date: str
    end_date: str
    trading_days: int
    net_cagr: float
    gross_cagr: float
    benchmark_cagr: float
    mean_excess_return_ann: float
    net_hac_t_stat: float
    net_hac_p_value: float
    excess_hac_t_stat: float
    excess_hac_p_value: float
    sharpe_ratio: float
    sortino_ratio: float
    benchmark_sharpe: float
    max_drawdown: float
    benchmark_max_drawdown: float
    calmar_ratio: float
    monthly_win_rate: float
    trade_count: int
    trade_win_rate: float
    payoff_ratio: float
    avg_exposure: float
    total_friction_drag: float


class RegimeBreakdownRow(BaseModel):
    """Performance stability breakdown within a single market regime."""

    regime: RegimeType
    trading_days: int
    share_of_days: float
    strategy_ann_return: float
    benchmark_ann_return: float
    excess_ann_return: float
    strategy_mdd: float
    benchmark_mdd: float
    daily_win_rate: float
    avg_exposure: float


class DailyEquityPoint(BaseModel):
    """Single daily point on the non-overlapping calendar-time portfolio equity curve."""

    date: str
    strategy_equity: float
    gross_equity: float
    benchmark_equity: float
    exposure: float
    regime: RegimeType


class TickerAttributionRow(BaseModel):
    """Per-ticker aggregated execution statistics across the Walk-Forward test."""

    ticker: str
    name: str
    trades: int
    win_rate: float
    mean_net_return: float
    total_weighted_contribution: float
    avg_quant_score: float
    avg_tsm_z: float
    avg_ewma_volatility: float = 0.0


class WalkForwardReport(BaseModel):
    """Complete anti-cheat Walk-Forward verification report ready for dashboard & export."""

    market: MarketType
    asset_mode: AssetModeType
    benchmark_ticker: str
    universe_size: int
    rebalance_count: int
    holding_days: int
    rebalance_step_days: int
    friction_used: FrictionConfig
    full_metrics: SegmentMetrics
    in_sample_metrics: Optional[SegmentMetrics] = None
    out_of_sample_metrics: Optional[SegmentMetrics] = None
    regime_breakdown: List[RegimeBreakdownRow] = Field(default_factory=list)
    ticker_attribution: List[TickerAttributionRow] = Field(default_factory=list)
    equity_curve: List[DailyEquityPoint] = Field(default_factory=list)
    trades: List[WalkForwardTrade] = Field(default_factory=list)
    statistical_verdict: str = ""
    executive_summary: str = ""


@dataclass
class _ActivePosition:
    ticker: str
    name: str
    signal_date: str
    entry_date: str
    planned_exit_idx: int
    regime: RegimeType
    tranche_weight: float
    entry_open: float
    quant_score: float
    hac_t_stat: float
    tsm_z_score: float
    ewma_volatility: float
    entry_deferred_days: int
    last_close: float
    cum_gross_factor: float = 1.0


def _compute_mdd_from_returns(daily_returns: np.ndarray) -> float:
    if len(daily_returns) == 0:
        return 0.0
    equity = np.cumprod(1.0 + daily_returns)
    equity = np.concatenate([[1.0], equity])
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / running_max
    return float(np.min(dd))


def _compute_segment_metrics(
    segment_name: str,
    dates: Sequence[str],
    net_rets: np.ndarray,
    gross_rets: np.ndarray,
    bm_rets: np.ndarray,
    exposures: np.ndarray,
    trades: Sequence[WalkForwardTrade],
    rf_annual: float,
) -> SegmentMetrics:
    n = len(net_rets)
    if n == 0:
        return SegmentMetrics(
            segment_name=segment_name,
            start_date="N/A",
            end_date="N/A",
            trading_days=0,
            net_cagr=0.0,
            gross_cagr=0.0,
            benchmark_cagr=0.0,
            mean_excess_return_ann=0.0,
            net_hac_t_stat=0.0,
            net_hac_p_value=1.0,
            excess_hac_t_stat=0.0,
            excess_hac_p_value=1.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            benchmark_sharpe=0.0,
            max_drawdown=0.0,
            benchmark_max_drawdown=0.0,
            calmar_ratio=0.0,
            monthly_win_rate=0.0,
            trade_count=0,
            trade_win_rate=0.0,
            payoff_ratio=0.0,
            avg_exposure=0.0,
            total_friction_drag=0.0,
        )

    years = max(n / 252.0, 1.0 / 252.0)
    net_eq_end = float(np.prod(1.0 + net_rets))
    gross_eq_end = float(np.prod(1.0 + gross_rets))
    bm_eq_end = float(np.prod(1.0 + bm_rets))

    net_cagr = float((net_eq_end ** (1.0 / years)) - 1.0) if net_eq_end > 0 else -1.0
    gross_cagr = float((gross_eq_end ** (1.0 / years)) - 1.0) if gross_eq_end > 0 else -1.0
    bm_cagr = float((bm_eq_end ** (1.0 / years)) - 1.0) if bm_eq_end > 0 else -1.0

    # Daily excess returns vs benchmark & vs risk-free
    rf_daily = rf_annual / 252.0
    excess_vs_bm = net_rets - bm_rets
    excess_vs_rf = net_rets - rf_daily
    bm_excess_vs_rf = bm_rets - rf_daily

    mean_excess_ann = float(np.mean(excess_vs_bm) * 252.0)

    # Newey-West HAC one-tailed t-tests on daily non-overlapping calendar-time returns
    net_hac_t, net_hac_p = compute_newey_west_hac_ttest(net_rets)
    ex_hac_t, ex_hac_p = compute_newey_west_hac_ttest(excess_vs_bm)

    vol_ann = float(np.std(net_rets, ddof=1) * np.sqrt(252.0)) if n >= 2 else 0.0
    bm_vol_ann = float(np.std(bm_rets, ddof=1) * np.sqrt(252.0)) if n >= 2 else 0.0

    sharpe = float((np.mean(excess_vs_rf) * 252.0) / vol_ann) if vol_ann > 1e-12 else 0.0
    bm_sharpe = float((np.mean(bm_excess_vs_rf) * 252.0) / bm_vol_ann) if bm_vol_ann > 1e-12 else 0.0

    neg_ex = np.minimum(excess_vs_rf, 0.0)
    downside_ann = float(np.sqrt(np.mean(neg_ex ** 2)) * np.sqrt(252.0))
    sortino = float((np.mean(excess_vs_rf) * 252.0) / downside_ann) if downside_ann > 1e-12 else 0.0

    mdd = _compute_mdd_from_returns(net_rets)
    bm_mdd = _compute_mdd_from_returns(bm_rets)
    calmar = float(net_cagr / abs(mdd)) if mdd < -1e-6 else 0.0

    # Non-overlapping monthly win rate
    df_tmp = pd.DataFrame({"date": pd.to_datetime(list(dates)), "ret": net_rets}).set_index("date")
    monthly_rets = df_tmp["ret"].resample("ME").apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    monthly_win_rate = (
        float(np.mean(monthly_rets.to_numpy(dtype=np.float64) > 0.0)) if len(monthly_rets) > 0 else 0.0
    )

    # Trade-level win rate & payoff ratio
    t_count = len(trades)
    if t_count > 0:
        t_nets = np.asarray([t.net_return for t in trades], dtype=np.float64)
        wins = t_nets[t_nets > 0.0]
        losses = t_nets[t_nets < 0.0]
        t_win_rate = float(len(wins) / t_count)
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(abs(np.mean(losses))) if len(losses) > 0 else 0.0
        payoff = float(avg_win / avg_loss) if avg_loss > 1e-12 else (99.0 if avg_win > 0 else 0.0)
    else:
        t_win_rate = 0.0
        payoff = 0.0

    total_friction_drag = float(gross_eq_end - net_eq_end)

    return SegmentMetrics(
        segment_name=segment_name,
        start_date=dates[0],
        end_date=dates[-1],
        trading_days=n,
        net_cagr=round(net_cagr, 6),
        gross_cagr=round(gross_cagr, 6),
        benchmark_cagr=round(bm_cagr, 6),
        mean_excess_return_ann=round(mean_excess_ann, 6),
        net_hac_t_stat=round(net_hac_t, 4),
        net_hac_p_value=round(net_hac_p, 6),
        excess_hac_t_stat=round(ex_hac_t, 4),
        excess_hac_p_value=round(ex_hac_p, 6),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        benchmark_sharpe=round(bm_sharpe, 4),
        max_drawdown=round(mdd, 6),
        benchmark_max_drawdown=round(bm_mdd, 6),
        calmar_ratio=round(calmar, 4),
        monthly_win_rate=round(monthly_win_rate, 4),
        trade_count=t_count,
        trade_win_rate=round(t_win_rate, 4),
        payoff_ratio=round(payoff, 4),
        avg_exposure=round(float(np.mean(exposures)), 4),
        total_friction_drag=round(total_friction_drag, 6),
    )


def run_strict_walk_forward_backtest(
    asset_bundles: Dict[str, StockRawBundle],
    benchmark_bundle: StockRawBundle,
    config: WalkForwardConfig,
    preloaded_sec_facts: Optional[Dict[str, Optional[dict]]] = None,
    preloaded_yf_cache: Optional[Dict[str, object]] = None,
    idle_sweep_bundle: Optional[StockRawBundle] = None,
) -> WalkForwardReport:
    """Execute strict calendar-time Walk-Forward backtest with zero look-ahead and real friction."""
    friction = config.friction or FrictionConfig.for_market(config.market, config.asset_mode)
    rf_annual = 0.015 if config.market == "TW" else 0.040
    rf_daily = rf_annual / 252.0

    bm_bars = clean_and_enrich_prices(benchmark_bundle.prices, market=config.market)
    bm_by_date: Dict[str, CleanedPriceBar] = {b.date: b for b in bm_bars}
    calendar_dates: List[str] = [b.date for b in bm_bars]
    date_to_idx: Dict[str, int] = {d: i for i, d in enumerate(calendar_dates)}

    # Pre-clean all universe bundles
    cleaned_universe: Dict[str, Dict[str, CleanedPriceBar]] = {}
    ordered_universe: Dict[str, List[CleanedPriceBar]] = {}
    names_by_ticker: Dict[str, str] = {}
    for ticker, bundle in asset_bundles.items():
        bars = clean_and_enrich_prices(bundle.prices, market=config.market)
        if len(bars) >= 60:
            cleaned_universe[bundle.ticker] = {b.date: b for b in bars}
            ordered_universe[bundle.ticker] = bars
            names_by_ticker[bundle.ticker] = bundle.name

    min_start_idx = max(config.lookback_trading_days, 60)
    if len(calendar_dates) <= min_start_idx + config.rebalance_step_days + 2:
        empty_seg = _compute_segment_metrics(
            "全期間", [], np.array([]), np.array([]), np.array([]), np.array([]), [], rf_annual
        )
        return WalkForwardReport(
            market=config.market,
            asset_mode=config.asset_mode,
            benchmark_ticker=benchmark_bundle.ticker,
            universe_size=len(cleaned_universe),
            rebalance_count=0,
            holding_days=config.holding_days,
            rebalance_step_days=config.rebalance_step_days,
            friction_used=friction,
            full_metrics=empty_seg,
            statistical_verdict="資料不足：基準指數歷史交易日數不足以執行 Walk-Forward 回測。",
            executive_summary="請確保至少有 2 年以上還原權息日線資料。",
        )

    num_tranches = max(1, int(round(config.holding_days / float(config.rebalance_step_days))))
    tranche_capital_share = 1.0 / float(num_tranches)

    quant_cfg = QuantConfig(
        asset_mode=config.asset_mode,
        use_dynamic_rf=config.use_dynamic_rf,
        significance_level=config.significance_level,
        min_tsm_z=config.min_tsm_z,
        max_vol_normalized_drawdown=config.max_vol_normalized_drawdown,
        max_single_weight=config.max_single_weight,
        target_annual_vol=config.target_annual_vol,
        enforce_liquidity_guard=config.enforce_liquidity_guard,
        enforce_fdr=config.enforce_fdr,
    )

    # Precompute signal schedule indices (strictly every rebalance_step_days)
    rebalance_indices = set(
        range(min_start_idx, len(calendar_dates) - 2, config.rebalance_step_days)
    )

    # Pending entry orders generated at T0 close -> executed at T0+1 Open (or deferred if TW limit-up)
    pending_entries: List[dict] = []
    active_positions: List[_ActivePosition] = []
    closed_trades: List[WalkForwardTrade] = []

    eval_dates: List[str] = []
    daily_net_rets: List[float] = []
    daily_gross_rets: List[float] = []
    daily_bm_rets: List[float] = []
    daily_exposures: List[float] = []
    daily_regimes: List[RegimeType] = []

    bm_price_points_all = [
        PricePoint(date=b.date, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume)
        for b in bm_bars
    ]
    current_regime: MarketRegimeState = classify_market_regime(
        bm_price_points_all[: min_start_idx + 1],
        market=config.market,
        benchmark_ticker=benchmark_bundle.ticker,
        as_of_date=calendar_dates[min_start_idx],
        config=config.regime_config,
    )

    rebalance_count = 0
    dates_by_ticker: Dict[str, List[str]] = {
        t: [b.date for b in bars] for t, bars in ordered_universe.items()
    }
    pts_by_ticker: Dict[str, List[PricePoint]] = {
        t: [
            PricePoint(
                date=b.date,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
            for b in bars
        ]
        for t, bars in ordered_universe.items()
    }
    period_allocated = 0.0
    period_invested: set[str] = set()
    prev_sweep_w = 0.0
    sweep_ep: Optional[Dict[str, Any]] = None

    # Precompute daily total return & close price map for idle cash sweep ETF (US: SGOV, TW: 00864B.TWO)
    resolved_sweep_etf: Optional[str] = None
    if config.idle_cash_sweep_etf:
        raw_sw = str(config.idle_cash_sweep_etf).strip().upper()
        if raw_sw in ("AUTO", "DEFAULT"):
            resolved_sweep_etf = DEFAULT_SWEEP_ETF_BY_MARKET[config.market]
        elif raw_sw == "SGOV" and config.market == "TW":
            resolved_sweep_etf = DEFAULT_SWEEP_ETF_BY_MARKET["TW"]
        else:
            resolved_sweep_etf = raw_sw

    sweep_ret_by_date: Dict[str, float] = {}
    sweep_px_by_date: Dict[str, float] = {}
    if resolved_sweep_etf:
        sw_bnd = idle_sweep_bundle
        if sw_bnd is None:
            from config import settings as _wf_settings
            from services.cache import load_cached_bundle

            for _cdir in (_wf_settings.CACHE_DIR / "strict_wf_history", _wf_settings.CACHE_DIR):
                sw_bnd = load_cached_bundle(resolved_sweep_etf, cache_dir=_cdir)
                if sw_bnd is not None and len(sw_bnd.prices) >= 60:
                    break
        if sw_bnd is not None and len(sw_bnd.prices) >= 2:
            sw_pts = sorted(sw_bnd.prices, key=lambda p: p.date)
            for _p in sw_pts:
                sweep_px_by_date[_p.date] = float(_p.close)
            for _i in range(1, len(sw_pts)):
                if sw_pts[_i - 1].close > 0:
                    sweep_ret_by_date[sw_pts[_i].date] = float(
                        (sw_pts[_i].close - sw_pts[_i - 1].close) / sw_pts[_i - 1].close
                    )

    def _flush_sweep_episode(exit_date_str: str) -> None:
        nonlocal sweep_ep
        if sweep_ep is None or sweep_ep["days"] <= 0:
            sweep_ep = None
            return
        avg_w = float(sweep_ep["w_sum"] / sweep_ep["days"])
        gross_r = float(sweep_ep["gross_factor"] - 1.0)
        net_r = float(sweep_ep["net_factor"] - 1.0)
        entry_px = float(sweep_ep["entry_px"])
        exit_px = float(sweep_px_by_date.get(exit_date_str, entry_px * (1.0 + gross_r)))
        sw_sym_label = str(resolved_sweep_etf or DEFAULT_SWEEP_ETF_BY_MARKET[config.market])
        closed_trades.append(
            WalkForwardTrade(
                signal_date=str(sweep_ep["start_date"]),
                entry_date=str(sweep_ep["start_date"]),
                exit_date=exit_date_str,
                ticker=sw_sym_label,
                name=f"閒置資金停泊短債 ({sw_sym_label} Cash Sweep)",
                regime_at_signal=sweep_ep["regime"],
                weight_in_tranche=round(avg_w / max(tranche_capital_share, 1e-6), 4),
                entry_open=round(entry_px, 4),
                exit_open=round(exit_px, 4),
                gross_return=round(gross_r, 6),
                net_return=round(net_r, 6),
                friction_cost=round(gross_r - net_r, 6),
                quant_score=0.0,
                hac_t_stat=0.0,
                tsm_z_score=0.0,
                ewma_volatility=0.0,
                entry_deferred_days=0,
                exit_deferred_days=0,
            )
        )
        sweep_ep = None

    # Pre-fetch cached free SEC EDGAR XBRL (US) or preloaded yfinance statements (TW) once per ticker
    sec_facts_cache: Dict[str, Optional[dict]] = dict(preloaded_sec_facts) if preloaded_sec_facts else {}
    yf_preload_cache: Dict[str, object] = dict(preloaded_yf_cache) if preloaded_yf_cache else {}
    if config.use_fundamental_composite_gate and config.asset_mode == "STOCK":
        from services.fundamental_fetcher import PreloadedYFTicker, preload_yf_ticker_data

        if config.market == "US":
            from config import settings as _wf_settings
            from services.fundamental_fetcher import _fetch_sec_company_facts

            _sec_dir = _wf_settings.CACHE_DIR / "sec_edgar_wf"
            for _t in ordered_universe.keys():
                if _t not in sec_facts_cache:
                    try:
                        sec_facts_cache[_t] = _fetch_sec_company_facts(_t, cache_dir=_sec_dir)
                    except Exception:
                        sec_facts_cache[_t] = None
                if sec_facts_cache[_t] is None and _t not in yf_preload_cache:
                    # Avoid live yfinance fallback inside the daily loop for non-SEC / ADR tickers
                    yf_preload_cache[_t] = PreloadedYFTicker(_t, fetch=False)
        else:
            for _t in ordered_universe.keys():
                if _t not in yf_preload_cache:
                    yf_preload_cache[_t] = preload_yf_ticker_data(_t)

    # Walk forward day by day starting from min_start_idx
    for idx in range(min_start_idx, len(calendar_dates)):
        today_str = calendar_dates[idx]
        prev_str = calendar_dates[idx - 1]

        # 1. Benchmark daily close-to-close return
        bm_today = bm_by_date[today_str]
        bm_prev = bm_by_date[prev_str]
        bm_ret = float((bm_today.close - bm_prev.close) / bm_prev.close) if bm_prev.close > 0 else 0.0

        day_gross_pnl = 0.0
        day_net_pnl = 0.0

        # Pre-compute same-day same-ticker rollover overlap weights (avoids fake double friction)
        exit_friction_scale: Dict[str, float] = {}
        entry_friction_scale: Dict[str, float] = {}
        if config.rollover_same_ticker and active_positions and pending_entries:
            exit_w_by_t: Dict[str, float] = {}
            for pos in active_positions:
                bar = cleaned_universe.get(pos.ticker, {}).get(today_str)
                if (
                    idx >= pos.planned_exit_idx
                    and bar is not None
                    and not (bar.is_limit_down_locked and idx < len(calendar_dates) - 1)
                ):
                    exit_w_by_t[pos.ticker] = exit_w_by_t.get(pos.ticker, 0.0) + (
                        pos.tranche_weight * tranche_capital_share
                    )
            enter_w_by_t: Dict[str, float] = {}
            for order in pending_entries:
                bar = cleaned_universe.get(order["ticker"], {}).get(today_str)
                if bar is not None and not bar.is_limit_up_locked:
                    enter_w_by_t[order["ticker"]] = enter_w_by_t.get(order["ticker"], 0.0) + (
                        order["tranche_weight"] * tranche_capital_share
                    )
            for t_sym, w_ex in exit_w_by_t.items():
                w_en = enter_w_by_t.get(t_sym, 0.0)
                if w_ex > 0.0 and w_en > 0.0:
                    w_overlap = min(w_ex, w_en)
                    exit_friction_scale[t_sym] = max(0.0, (w_ex - w_overlap) / w_ex)
                    entry_friction_scale[t_sym] = max(0.0, (w_en - w_overlap) / w_en)

        # 2. Process scheduled exits at TODAY's Open (with TW limit-down deferral)
        still_active: List[_ActivePosition] = []
        for pos in active_positions:
            bar = cleaned_universe.get(pos.ticker, {}).get(today_str)
            port_w = pos.tranche_weight * tranche_capital_share
            if idx >= pos.planned_exit_idx and bar is not None:
                if bar.is_limit_down_locked and idx < len(calendar_dates) - 1:
                    # Cannot sell on TW limit-down lock day: carry position close-to-close & defer
                    c2c = (bar.close - pos.last_close) / pos.last_close if pos.last_close > 0 else 0.0
                    day_gross_pnl += port_w * c2c
                    day_net_pnl += port_w * c2c
                    pos.cum_gross_factor *= 1.0 + c2c
                    pos.last_close = bar.close
                    still_active.append(pos)
                    continue

                # Exit at today's Open (overlap with same-day re-entry pays zero redundant exit friction)
                overnight_ret = (bar.open - pos.last_close) / pos.last_close if pos.last_close > 0 else 0.0
                eff_exit_cost = friction.exit_cost_rate * exit_friction_scale.get(pos.ticker, 1.0)
                day_gross_pnl += port_w * overnight_ret
                day_net_pnl += port_w * (overnight_ret - eff_exit_cost)

                gross_total = (bar.open / pos.entry_open) - 1.0 if pos.entry_open > 0 else 0.0
                net_total = ((1.0 + gross_total) * (1.0 - eff_exit_cost) / (1.0 + friction.entry_cost_rate)) - 1.0
                closed_trades.append(
                    WalkForwardTrade(
                        signal_date=pos.signal_date,
                        entry_date=pos.entry_date,
                        exit_date=today_str,
                        ticker=pos.ticker,
                        name=pos.name,
                        regime_at_signal=pos.regime,
                        weight_in_tranche=round(pos.tranche_weight, 4),
                        entry_open=round(pos.entry_open, 4),
                        exit_open=round(bar.open, 4),
                        gross_return=round(float(gross_total), 6),
                        net_return=round(float(net_total), 6),
                        friction_cost=round(float(gross_total - net_total), 6),
                        quant_score=pos.quant_score,
                        hac_t_stat=pos.hac_t_stat,
                        tsm_z_score=pos.tsm_z_score,
                        ewma_volatility=round(pos.ewma_volatility, 4),
                        entry_deferred_days=pos.entry_deferred_days,
                        exit_deferred_days=max(0, idx - pos.planned_exit_idx),
                    )
                )
            else:
                # Hold through today's close
                if bar is not None and pos.last_close > 0:
                    c2c = (bar.close - pos.last_close) / pos.last_close
                    day_gross_pnl += port_w * c2c
                    day_net_pnl += port_w * c2c
                    pos.cum_gross_factor *= 1.0 + c2c
                    pos.last_close = bar.close
                still_active.append(pos)
        active_positions = still_active

        # 3. Execute pending T0+1 Open entries (with TW limit-up deferral up to 5 days)
        remaining_pending: List[dict] = []
        for order in pending_entries:
            bar = cleaned_universe.get(order["ticker"], {}).get(today_str)
            if bar is None:
                if order["deferred"] < 5:
                    order["deferred"] += 1
                    remaining_pending.append(order)
                continue
            if bar.is_limit_up_locked:
                if order["deferred"] < 5:
                    order["deferred"] += 1
                    remaining_pending.append(order)
                continue

            # Filled at today's Open -> mark-to-market to today's Close
            port_w = order["tranche_weight"] * tranche_capital_share
            entry_cost = friction.entry_cost_rate * entry_friction_scale.get(order["ticker"], 1.0)
            intraday_ret = (bar.close - bar.open) / bar.open if bar.open > 0 else 0.0
            day_gross_pnl += port_w * intraday_ret
            day_net_pnl += port_w * (intraday_ret - entry_cost)

            active_positions.append(
                _ActivePosition(
                    ticker=order["ticker"],
                    name=order["name"],
                    signal_date=order["signal_date"],
                    entry_date=today_str,
                    planned_exit_idx=min(len(calendar_dates) - 1, idx + config.holding_days),
                    regime=order["regime"],
                    tranche_weight=order["tranche_weight"],
                    entry_open=bar.open,
                    quant_score=order["quant_score"],
                    hac_t_stat=order["hac_t_stat"],
                    tsm_z_score=order["tsm_z_score"],
                    ewma_volatility=order["ewma_volatility"],
                    entry_deferred_days=order["deferred"],
                    last_close=bar.close,
                    cum_gross_factor=1.0 + intraday_ret,
                )
            )
        pending_entries = remaining_pending

        # 4. Record daily portfolio return & exposure (strictly after idx > min_start_idx)
        total_exposure = min(
            1.0, sum(p.tranche_weight * tranche_capital_share for p in active_positions)
        )
        idle_w = max(0.0, 1.0 - total_exposure)
        if config.idle_cash_sweep_etf:
            can_sweep = (
                idle_w > 1e-6
                and (
                    len(active_positions) >= config.idle_sweep_min_holdings
                    or current_regime.regime == "BEAR"
                )
            )
            cur_sweep_w = idle_w if can_sweep else 0.0
            if idx in rebalance_indices and sweep_ep is not None:
                _flush_sweep_episode(today_str)
            if cur_sweep_w > 1e-6:
                sw_day_r = sweep_ret_by_date.get(today_str, rf_daily)
                sw_turn_cost = abs(cur_sweep_w - prev_sweep_w) * 0.0005
                day_gross_pnl += cur_sweep_w * sw_day_r
                day_net_pnl += cur_sweep_w * sw_day_r - sw_turn_cost
                if idx > min_start_idx:
                    if sweep_ep is None:
                        sweep_ep = {
                            "start_date": today_str,
                            "entry_px": sweep_px_by_date.get(today_str, 100.0),
                            "regime": current_regime.regime,
                            "w_sum": 0.0,
                            "days": 0,
                            "gross_factor": 1.0,
                            "net_factor": 1.0,
                        }
                    sweep_ep["w_sum"] += cur_sweep_w
                    sweep_ep["days"] += 1
                    sweep_ep["gross_factor"] *= 1.0 + sw_day_r
                    sweep_ep["net_factor"] *= 1.0 + sw_day_r - (sw_turn_cost / max(cur_sweep_w, 1e-6))
            else:
                if prev_sweep_w > 1e-6:
                    day_net_pnl -= prev_sweep_w * 0.0005
                    if sweep_ep is not None:
                        sweep_ep["net_factor"] *= max(0.0, 1.0 - 0.0005)
                if sweep_ep is not None:
                    _flush_sweep_episode(today_str)
            prev_sweep_w = cur_sweep_w
        elif config.cash_earns_rf and idle_w > 1e-6:
            cash_ret = idle_w * rf_daily
            day_gross_pnl += cash_ret
            day_net_pnl += cash_ret

        if idx > min_start_idx:
            eval_dates.append(today_str)
            daily_gross_rets.append(float(day_gross_pnl))
            daily_net_rets.append(float(day_net_pnl))
            daily_bm_rets.append(bm_ret)
            daily_exposures.append(float(total_exposure))
            daily_regimes.append(current_regime.regime)

        # 5. Generate new signals at TODAY's close (T0) -> queued for T0+1 Open execution
        is_rebal_day = idx in rebalance_indices
        if is_rebal_day:
            rebalance_count += 1
            period_allocated = 0.0
            period_invested = set()

        should_scan_today = is_rebal_day or (
            config.daily_staggered_entry and idx >= min_start_idx and idx < len(calendar_dates) - 2
        )
        if should_scan_today:
            bm_slice = bm_price_points_all[: idx + 1]
            current_regime = classify_market_regime(
                bm_slice,
                market=config.market,
                benchmark_ticker=benchmark_bundle.ticker,
                as_of_date=today_str,
                config=config.regime_config,
            )
            regime_cap = current_regime.risk_multiplier if config.use_regime_filter else 1.0
            avail_budget = max(0.0, regime_cap - period_allocated) if config.daily_staggered_entry else regime_cap

            if config.daily_staggered_entry and (
                avail_budget <= 1e-6 or len(period_invested) >= len(ordered_universe)
            ):
                continue

            # Build strictly point-in-time <= today_str bundles for eligible universe tickers
            pit_bundles: List[StockRawBundle] = []
            for ticker in ordered_universe.keys():
                if config.daily_staggered_entry and ticker in period_invested:
                    continue
                pos_r = bisect_right(dates_by_ticker[ticker], today_str)
                if pos_r < 60:
                    continue
                window_pts = pts_by_ticker[ticker][max(0, pos_r - (config.lookback_trading_days + 1)) : pos_r]
                pit_bundles.append(
                    StockRawBundle(
                        ticker=ticker,
                        name=names_by_ticker[ticker],
                        market=config.market,
                        prices=window_pts,
                    )
                )

            if pit_bundles:
                quant_results = evaluate_batch(
                    pit_bundles,
                    config=quant_cfg,
                    market_regime=current_regime.regime,
                )
                if config.use_fundamental_composite_gate:
                    from services.fundamental_fetcher import (
                        compute_deterministic_composite_score,
                        fetch_point_in_time_fundamentals,
                    )

                    pit_by_t = {b.ticker: b for b in pit_bundles}
                    gated_results = []
                    for qr in quant_results:
                        if qr.is_statistically_submartingale:
                            b_obj = pit_by_t.get(qr.ticker)
                            try:
                                pit_f = fetch_point_in_time_fundamentals(
                                    ticker=qr.ticker,
                                    market=config.market,
                                    eval_date=today_str,
                                    prices_df=(b_obj.prices if b_obj is not None else None),
                                    sec_company_facts=sec_facts_cache.get(qr.ticker),
                                    use_sec_edgar=(sec_facts_cache.get(qr.ticker) is not None),
                                    ticker_obj=yf_preload_cache.get(qr.ticker),
                                )
                            except Exception:
                                pit_f = None
                            comp = compute_deterministic_composite_score(
                                quant_score=qr.quant_score,
                                fundamentals=pit_f,
                                threshold=config.fundamental_composite_threshold,
                            )
                            if not comp.passed_threshold:
                                qr = qr.model_copy(
                                    update={
                                        "is_statistically_submartingale": False,
                                        "target_vol_weight": 0.0,
                                        "rejection_reasons": list(qr.rejection_reasons)
                                        + [
                                            f"綜合分數未達門檻 ({comp.composite_score:.1f} < {comp.threshold:.0f})"
                                        ],
                                    }
                                )
                        gated_results.append(qr)
                    quant_results = gated_results

                if config.daily_staggered_entry:
                    newly_passed = [q for q in quant_results if q.is_statistically_submartingale]
                    newly_passed.sort(key=lambda item: item.quant_score, reverse=True)
                    for q in newly_passed:
                        if avail_budget <= 1e-6:
                            break
                        ewma_v = (
                            float(q.ewma_volatility)
                            if (q.ewma_volatility is not None and q.ewma_volatility > 1e-6)
                            else float(q.annualized_volatility)
                        )
                        desired_w = (
                            min(config.max_single_weight, config.target_annual_vol / ewma_v)
                            if ewma_v > 1e-6
                            else config.max_single_weight
                        )
                        alloc_w = min(avail_budget, desired_w)
                        if alloc_w <= 1e-6:
                            continue
                        pending_entries.append(
                            {
                                "ticker": q.ticker,
                                "name": names_by_ticker.get(q.ticker, q.ticker),
                                "signal_date": today_str,
                                "regime": current_regime.regime,
                                "tranche_weight": alloc_w,
                                "quant_score": q.quant_score,
                                "hac_t_stat": q.hac_t_statistic if q.hac_t_statistic is not None else q.t_statistic,
                                "tsm_z_score": q.tsm_z_score or 0.0,
                                "ewma_volatility": ewma_v,
                                "deferred": 0,
                            }
                        )
                        period_allocated += alloc_w
                        avail_budget = max(0.0, avail_budget - alloc_w)
                        period_invested.add(q.ticker)
                else:
                    regime_for_alloc = current_regime if config.use_regime_filter else None
                    weights = allocate_vol_scaled_weights(
                        quant_results,
                        regime_state=regime_for_alloc,
                        target_annual_vol=config.target_annual_vol,
                        max_single_weight=config.max_single_weight,
                    )
                    res_by_ticker = {r.ticker: r for r in quant_results}
                    for ticker, w in weights.items():
                        q = res_by_ticker[ticker]
                        pending_entries.append(
                            {
                                "ticker": ticker,
                                "name": names_by_ticker.get(ticker, ticker),
                                "signal_date": today_str,
                                "regime": current_regime.regime,
                                "tranche_weight": w,
                                "quant_score": q.quant_score,
                                "hac_t_stat": q.hac_t_statistic if q.hac_t_statistic is not None else q.t_statistic,
                                "tsm_z_score": q.tsm_z_score or 0.0,
                                "ewma_volatility": (
                                    q.ewma_volatility
                                    if q.ewma_volatility is not None
                                    else q.annualized_volatility
                                ),
                                "deferred": 0,
                            }
                        )

    # Flush any still-open SGOV cash sweep episode at end of backtest
    if sweep_ep is not None and eval_dates:
        _flush_sweep_episode(eval_dates[-1])

    # Convert daily series to arrays & build equity curve
    net_arr = np.asarray(daily_net_rets, dtype=np.float64)
    gross_arr = np.asarray(daily_gross_rets, dtype=np.float64)
    bm_arr = np.asarray(daily_bm_rets, dtype=np.float64)
    exp_arr = np.asarray(daily_exposures, dtype=np.float64)

    strat_eq = np.cumprod(1.0 + net_arr)
    gross_eq = np.cumprod(1.0 + gross_arr)
    bm_eq = np.cumprod(1.0 + bm_arr)

    equity_curve = [
        DailyEquityPoint(
            date=d,
            strategy_equity=round(float(se), 5),
            gross_equity=round(float(ge), 5),
            benchmark_equity=round(float(be), 5),
            exposure=round(float(ex), 4),
            regime=rg,
        )
        for d, se, ge, be, ex, rg in zip(
            eval_dates, strat_eq, gross_eq, bm_eq, exp_arr, daily_regimes
        )
    ]

    # Full, IS, and OOS segment metrics (keep stock-picking win rate & payoff pure on active stock trades)
    active_stock_trades = [t for t in closed_trades if not t.name.startswith("閒置資金停泊")]
    full_metrics = _compute_segment_metrics(
        "全期間 (Full)", eval_dates, net_arr, gross_arr, bm_arr, exp_arr, active_stock_trades, rf_annual
    )

    split_idx = int(len(eval_dates) * config.is_split_ratio)
    is_metrics: Optional[SegmentMetrics] = None
    oos_metrics: Optional[SegmentMetrics] = None
    if split_idx >= 20 and (len(eval_dates) - split_idx) >= 20:
        split_date = eval_dates[split_idx]
        is_trades = [t for t in active_stock_trades if t.signal_date < split_date]
        oos_trades = [t for t in active_stock_trades if t.signal_date >= split_date]
        is_metrics = _compute_segment_metrics(
            "樣本內 (IS)",
            eval_dates[:split_idx],
            net_arr[:split_idx],
            gross_arr[:split_idx],
            bm_arr[:split_idx],
            exp_arr[:split_idx],
            is_trades,
            rf_annual,
        )
        oos_metrics = _compute_segment_metrics(
            "樣本外 (OOS)",
            eval_dates[split_idx:],
            net_arr[split_idx:],
            gross_arr[split_idx:],
            bm_arr[split_idx:],
            exp_arr[split_idx:],
            oos_trades,
            rf_annual,
        )

    # Regime breakdown (BULL / SIDEWAYS / BEAR)
    regime_rows: List[RegimeBreakdownRow] = []
    total_days = len(eval_dates)
    for rg in ("BULL", "SIDEWAYS", "BEAR"):
        mask = np.asarray([r == rg for r in daily_regimes], dtype=bool)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        r_net = net_arr[mask]
        r_bm = bm_arr[mask]
        r_exp = exp_arr[mask]
        strat_ann = float(np.mean(r_net) * 252.0)
        bm_ann = float(np.mean(r_bm) * 252.0)
        regime_rows.append(
            RegimeBreakdownRow(
                regime=rg,  # type: ignore[arg-type]
                trading_days=cnt,
                share_of_days=round(cnt / float(total_days), 4),
                strategy_ann_return=round(strat_ann, 6),
                benchmark_ann_return=round(bm_ann, 6),
                excess_ann_return=round(strat_ann - bm_ann, 6),
                strategy_mdd=round(_compute_mdd_from_returns(r_net), 6),
                benchmark_mdd=round(_compute_mdd_from_returns(r_bm), 6),
                daily_win_rate=round(float((r_net > 0.0).mean()), 4),
                avg_exposure=round(float(np.mean(r_exp)), 4),
            )
        )

    # Per-ticker attribution
    by_ticker: Dict[str, List[WalkForwardTrade]] = {}
    for t in closed_trades:
        by_ticker.setdefault(t.ticker, []).append(t)

    attribution_rows: List[TickerAttributionRow] = []
    for ticker, tlist in by_ticker.items():
        nets = [t.net_return for t in tlist]
        contrib = sum(t.net_return * t.weight_in_tranche * tranche_capital_share for t in tlist)
        attribution_rows.append(
            TickerAttributionRow(
                ticker=ticker,
                name=tlist[0].name,
                trades=len(tlist),
                win_rate=round(float(sum(1 for x in nets if x > 0.0) / len(nets)), 4),
                mean_net_return=round(float(np.mean(nets)), 6),
                total_weighted_contribution=round(float(contrib), 6),
                avg_quant_score=round(float(np.mean([t.quant_score for t in tlist])), 2),
                avg_tsm_z=round(float(np.mean([t.tsm_z_score for t in tlist])), 3),
                avg_ewma_volatility=round(float(np.mean([t.ewma_volatility for t in tlist])), 4),
            )
        )
    attribution_rows.sort(key=lambda r: r.total_weighted_contribution, reverse=True)

    # Objective statistical verdict & executive summary
    verdict, summary = _build_statistical_verdict(
        market=config.market,
        asset_mode=config.asset_mode,
        benchmark_ticker=benchmark_bundle.ticker,
        full_m=full_metrics,
        oos_m=oos_metrics,
        alpha=config.significance_level,
    )

    return WalkForwardReport(
        market=config.market,
        asset_mode=config.asset_mode,
        benchmark_ticker=benchmark_bundle.ticker,
        universe_size=len(cleaned_universe),
        rebalance_count=rebalance_count,
        holding_days=config.holding_days,
        rebalance_step_days=config.rebalance_step_days,
        friction_used=friction,
        full_metrics=full_metrics,
        in_sample_metrics=is_metrics,
        out_of_sample_metrics=oos_metrics,
        regime_breakdown=regime_rows,
        ticker_attribution=attribution_rows,
        equity_curve=equity_curve,
        trades=closed_trades,
        statistical_verdict=verdict,
        executive_summary=summary,
    )


def _build_statistical_verdict(
    market: MarketType,
    asset_mode: AssetModeType,
    benchmark_ticker: str,
    full_m: SegmentMetrics,
    oos_m: Optional[SegmentMetrics],
    alpha: float,
) -> Tuple[str, str]:
    """Generate a brutally honest statistical verdict without overclaiming."""
    ref = oos_m if (oos_m is not None and oos_m.trading_days >= 60) else full_m
    ref_label = "樣本外 (OOS)" if ref is oos_m else "全期間"

    submart_pass = ref.net_hac_p_value < alpha and ref.net_cagr > 0.0
    alpha_pass = ref.excess_hac_p_value < alpha and ref.mean_excess_return_ann > 0.0
    risk_improved = (ref.sharpe_ratio > ref.benchmark_sharpe) or (
        abs(ref.max_drawdown) < abs(ref.benchmark_max_drawdown) * 0.80
    )

    if submart_pass and alpha_pass:
        verdict = (
            f"✅ 統計顯著通過（{ref_label} 淨報酬 HAC p={ref.net_hac_p_value:.4f} < {alpha}，"
            f"超額報酬 HAC p={ref.excess_hac_p_value:.4f} < {alpha}）：具備實證下鞅正漂移與顯著超額 Alpha。"
        )
    elif submart_pass and risk_improved:
        verdict = (
            f"🟡 實證下鞅成立＋風控顯著改善（{ref_label} 淨報酬 HAC p={ref.net_hac_p_value:.4f} < {alpha}，"
            f"但超額報酬未達顯著 p={ref.excess_hac_p_value:.4f}）：策略核心價值在於壓低回撤（MDD {ref.max_drawdown:.1%} vs 基準 {ref.benchmark_max_drawdown:.1%}）"
            f"與提升風險調整報酬（夏普 {ref.sharpe_ratio:.2f} vs 基準 {ref.benchmark_sharpe:.2f}）。"
        )
    elif submart_pass:
        verdict = (
            f"🟡 淨報酬顯著為正但未擊敗大盤（{ref_label} 淨報酬 HAC p={ref.net_hac_p_value:.4f}，"
            f"超額報酬 {ref.mean_excess_return_ann:+.1%}/年, p={ref.excess_hac_p_value:.4f}）：正報酬主要來自市場風險溢酬，建議與被動持有 {benchmark_ticker} 審慎權衡。"
        )
    else:
        verdict = (
            f"❌ 統計檢定未通過（{ref_label} 淨報酬 HAC t={ref.net_hac_t_stat:.2f}, p={ref.net_hac_p_value:.4f} >= {alpha}）："
            f"扣除交易摩擦與執行延遲後，本參數組在此標的池上不具統計顯著的正向期望值，切勿盲目投入實盤。"
        )

    summary = (
        f"【{market} / {asset_mode} 雙軌嚴格 Walk-Forward 結論】\n"
        f"- 評估基準：{benchmark_ticker}｜全期間淨年化報酬 {full_m.net_cagr:+.2%}（基準 {full_m.benchmark_cagr:+.2%}），"
        f"夏普比率 {full_m.sharpe_ratio:.2f}（基準 {full_m.benchmark_sharpe:.2f}），"
        f"最大回撤 {full_m.max_drawdown:.2%}（基準 {full_m.benchmark_max_drawdown:.2%}）。\n"
        f"- 實證下鞅檢定（{ref_label}）：日淨報酬 HAC t={ref.net_hac_t_stat:.2f} (p={ref.net_hac_p_value:.4f})｜"
        f"超額報酬 HAC t={ref.excess_hac_t_stat:.2f} (p={ref.excess_hac_p_value:.4f})｜"
        f"交易勝率 {ref.trade_win_rate:.1%}｜盈虧比 {ref.payoff_ratio:.2f}｜平均曝險 {ref.avg_exposure:.1%}。"
    )
    return verdict, summary


def generate_markdown_report(report: WalkForwardReport) -> str:
    """Render a complete, objective Markdown analysis report suitable for download or display."""
    f = report.friction_used
    lines = [
        f"# 嚴格 Walk-Forward 量化驗證與分析報告 ({report.market} / {report.asset_mode})",
        "",
        f"> **統計檢定判決**：{report.statistical_verdict}",
        "",
        "## 1. 驗證設定與防作弊規格",
        f"- **標的池規模**：{report.universe_size} 檔｜**對照基準**：`{report.benchmark_ticker}`",
        f"- **再平衡頻率**：每 `{report.rebalance_step_days}` 交易日｜**梯次持有期**：`{report.holding_days}` 交易日｜**總再平衡次數**：{report.rebalance_count}",
        f"- **執行模型**：T0 收盤產生訊號 → **T+1 開盤價進場** → T1 開盤價出場（含台股 ±10% 漲跌停鎖死順延）",
        f"- **交易摩擦**：單邊手續費 `{f.commission_rate * f.commission_discount:.4%}`｜賣出證交稅 `{f.sell_tax_rate:.2%}`｜單邊滑價 `{f.slippage_rate:.2%}`",
        "",
        "## 2. 全期間 vs. 樣本內 (IS) vs. 樣本外 (OOS) 核心績效與統計檢定",
        "",
        "| 區間 | 起迄日期 | 淨年化報酬 | 基準年化 | 年化超額報酬 | 淨報酬 HAC t (p) | 超額 HAC t (p) | 夏普 (基準) | Sortino | 最大回撤 (基準) | 月勝率 | 交易勝率 | 盈虧比 | 平均曝險 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for seg in [report.full_metrics, report.in_sample_metrics, report.out_of_sample_metrics]:
        if seg is None or seg.trading_days == 0:
            continue
        lines.append(
            f"| {seg.segment_name} | {seg.start_date} ~ {seg.end_date} | "
            f"{seg.net_cagr:+.2%} | {seg.benchmark_cagr:+.2%} | {seg.mean_excess_return_ann:+.2%} | "
            f"{seg.net_hac_t_stat:.2f} ({seg.net_hac_p_value:.4f}) | "
            f"{seg.excess_hac_t_stat:.2f} ({seg.excess_hac_p_value:.4f}) | "
            f"{seg.sharpe_ratio:.2f} ({seg.benchmark_sharpe:.2f}) | {seg.sortino_ratio:.2f} | "
            f"{seg.max_drawdown:.2%} ({seg.benchmark_max_drawdown:.2%}) | "
            f"{seg.monthly_win_rate:.1%} | {seg.trade_win_rate:.1%} | {seg.payoff_ratio:.2f} | {seg.avg_exposure:.1%} |"
        )

    if report.regime_breakdown:
        lines.extend(
            [
                "",
                "## 3. 市場體制穩定度拆解（多頭 / 盤整 / 空頭）",
                "",
                "| 市場體制 | 交易日數 (佔比) | 策略年化報酬 | 基準年化報酬 | 年化超額 | 策略 MDD | 基準 MDD | 日勝率 | 平均曝險 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in report.regime_breakdown:
            lines.append(
                f"| **{row.regime}** | {row.trading_days} ({row.share_of_days:.1%}) | "
                f"{row.strategy_ann_return:+.2%} | {row.benchmark_ann_return:+.2%} | "
                f"{row.excess_ann_return:+.2%} | {row.strategy_mdd:.2%} | {row.benchmark_mdd:.2%} | "
                f"{row.daily_win_rate:.1%} | {row.avg_exposure:.1%} |"
            )

    if report.ticker_attribution:
        lines.extend(
            [
                "",
                "## 4. 個別標的績效歸因明細",
                "",
                "| 代號 | 名稱 | 交易次數 | 交易勝率 | 平均淨報酬 | 組合加權貢獻 | 平均量化分 | 平均 TSM Z |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for attr in report.ticker_attribution:
            lines.append(
                f"| `{attr.ticker}` | {attr.name} | {attr.trades} | {attr.win_rate:.1%} | "
                f"{attr.mean_net_return:+.2%} | {attr.total_weighted_contribution:+.2%} | "
                f"{attr.avg_quant_score:.1f} | {attr.avg_tsm_z:+.2f} |"
            )

    lines.extend(["", "---", "*本報表由防作弊日曆時間 Walk-Forward 引擎產出，僅供客觀量化研究參考。*"])
    return "\n".join(lines)
