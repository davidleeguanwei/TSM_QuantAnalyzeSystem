"""Dynamic Stock Ranking, Growth Profile Classification & Fair Value Engine (SPEC 07).

Strictly zero-mock & zero-lookahead:
- All metrics (CAGR, MDD, Volatility, Sharpe, Sortino, HAC t_obs, directional R^2) are
  computed dynamically from real daily OHLCV history.
- US historical financials are extracted from official SEC EDGAR Company Facts XBRL API
  with hard `filing_date <= eval_date` filtering; TW / ETF / supplementary data use
  yfinance statements with conservative `quarter_end + 45d <= eval_date` filing lag.
- Every valuation model includes explicit fallback logic and a human-readable
  `basis_note` (計算基準說明), never returning NaN or hardcoded placeholders.
"""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from config import settings
from engines.portfolio_diagnostics import resolve_ticker_sector
from models.schemas import MarketType
from services.fundamental_fetcher import (
    DEFAULT_FILING_LAG_DAYS,
    DILUTED_EPS_XBRL_TAGS,
    REVENUE_XBRL_TAGS,
    VALID_SEC_FORMS,
    _fetch_sec_company_facts,
    _to_date,
    extract_sec_quarterly_series,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Profile Definitions
# ---------------------------------------------------------------------------

GrowthProfileType = Literal[
    "穩定複利型",
    "高爆發成長型",
    "高波動成長型",
    "成熟價值／現金牛型",
    "題材脈衝型",
    "防禦牛皮型",
    "區間盤整／無趨勢型",
    "景氣循環型",
    "金融／利率敏感型",
    "債券／固定收益型",
    "槓桿／衍生性商品型",
    "高股息型",
    "價值陷阱／結構性衰退型",
]

ALL_GROWTH_PROFILES: Tuple[str, ...] = (
    "全部",
    "穩定複利型",
    "高爆發成長型",
    "高波動成長型",
    "成熟價值／現金牛型",
    "題材脈衝型",
    "防禦牛皮型",
    "區間盤整／無趨勢型",
    "景氣循環型",
    "金融／利率敏感型",
    "債券／固定收益型",
    "槓桿／衍生性商品型",
    "高股息型",
    "價值陷阱／結構性衰退型",
)

FINANCIAL_SECTOR_KEYWORDS: Tuple[str, ...] = (
    "金融",
    "銀行",
    "金控",
    "保險",
    "證券",
    "financial",
    "bank",
    "insurance",
    "capital markets",
)

CYCLICAL_SECTOR_KEYWORDS: Tuple[str, ...] = (
    "航運",
    "鋼鐵",
    "塑化",
    "面板",
    "記憶體",
    "原物料",
    "能源",
    "shipping",
    "steel",
    "petrochemical",
    "materials",
    "basic materials",
    "energy",
    "memory",
    "oil",
    "gas",
    "marine",
)

NON_CYCLICAL_ASSET_LIGHT_KEYWORDS: Tuple[str, ...] = (
    "軟體",
    "網路",
    "生技",
    "醫療",
    "software",
    "internet",
    "biotech",
    "healthcare",
)

CYCLICAL_TICKERS = {
    "MU",
    "WDC",
    "STX",
    "SNDK",
    "XOM",
    "CVX",
    "COP",
    "SLB",
    "FCX",
    "NUE",
    "CLF",
    "ZIM",
    "2603.TW",
    "2609.TW",
    "2615.TW",
    "2002.TW",
    "1301.TW",
    "1303.TW",
    "1326.TW",
    "6505.TW",
    "2408.TW",
    "2344.TW",
    "2409.TW",
    "3481.TW",
}

BOND_ETF_TICKERS = {
    "TLT",
    "IEF",
    "SHY",
    "SGOV",
    "BIL",
    "AGG",
    "BND",
    "VGLT",
    "VGSH",
    "LQD",
    "HYG",
    "00679B.TWO",
    "00687B.TWO",
    "00719B.TWO",
    "00864B.TWO",
    "00937B.TWO",
    "00720B.TWO",
    "00751B.TWO",
}

HIGH_DIV_ETF_TICKERS = {
    "SCHD",
    "VYM",
    "HDV",
    "SPYD",
    "0056.TW",
    "00878.TW",
    "00919.TW",
    "00713.TW",
    "00929.TW",
    "00940.TW",
}

LEVERAGED_STRATEGY_ETF_TICKERS = {
    "TQQQ",
    "SQQQ",
    "SOXL",
    "SOXS",
    "UPRO",
    "SPXU",
    "QLD",
    "QID",
    "SSO",
    "SDS",
    "TSLL",
    "NVDL",
    "NVDS",
    "CONY",
    "MSTY",
    "JEPI",
    "JEPQ",
    "QYLD",
    "XYLD",
    "RYLD",
    "00631L.TW",
    "00632R.TW",
    "00675L.TW",
    "00676R.TW",
    "00680L.TWO",
    "00681R.TWO",
    "00664R.TW",
    "00633L.TW",
    "00634R.TW",
    "00670L.TW",
    "00671R.TW",
}

LEVERAGED_ETF_NAME_KEYWORDS: Tuple[str, ...] = (
    "2x",
    "3x",
    "ultra ",
    "ultrapro",
    "inverse",
    "leveraged",
    "covered call",
    "option income",
    "正2",
    "反1",
    "槓桿",
    "反向",
)

LOW_FIT_DISTANCE_THRESHOLD = 2.5

PROFILE_MARGIN_BANDS: Dict[str, float] = {
    "債券／固定收益型": 0.08,
    "防禦牛皮型": 0.10,
    "高股息型": 0.10,
    "穩定複利型": 0.15,
    "高爆發成長型": 0.15,
    "成熟價值／現金牛型": 0.15,
    "金融／利率敏感型": 0.15,
    "區間盤整／無趨勢型": 0.15,
    "價值陷阱／結構性衰退型": 0.15,
    "高波動成長型": 0.20,
    "題材脈衝型": 0.20,
    "景氣循環型": 0.20,
}


def get_profile_margin_band(profile: str) -> float:
    """Return volatility-calibrated safety margin band (e.g. 0.08 / 0.10 / 0.15 / 0.20)."""
    return float(PROFILE_MARGIN_BANDS.get(profile, 0.15))

EQUITY_XBRL_TAGS: Tuple[str, ...] = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)

SHARES_XBRL_TAGS: Tuple[str, ...] = (
    "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)

RANKING_CACHE_TTL_HOURS = 12
TRADING_DAYS_PER_YEAR = 252

# Canonical feature centroids for Euclidean distance fallback:
# (t_obs_all, trend_r2_all, t_obs_1y, trend_r2_1y, volatility_1y, sortino_1y)
_PROFILE_CENTROIDS: Dict[GrowthProfileType, Tuple[float, float, float, float, float, float]] = {
    "穩定複利型": (2.2, 0.85, 1.6, 0.70, 0.20, 1.8),
    "高爆發成長型": (3.0, 0.85, 2.0, 0.70, 0.30, 1.8),
    "高波動成長型": (1.8, 0.70, 1.0, 0.45, 0.52, 0.9),
    "成熟價值／現金牛型": (1.6, 0.80, 0.6, 0.35, 0.30, 0.7),
    "題材脈衝型": (0.4, 0.25, 3.0, 0.80, 0.40, 2.2),
    "防禦牛皮型": (1.0, 0.85, 0.8, 0.65, 0.12, 1.0),
    "區間盤整／無趨勢型": (0.0, 0.05, 0.0, 0.05, 0.25, 0.0),
    "景氣循環型": (0.6, 0.20, 0.2, 0.15, 0.38, 0.4),
    "價值陷阱／結構性衰退型": (-2.2, -0.80, -1.5, -0.60, 0.35, -0.8),
}
# Feature scales for Euclidean distance fallback: emphasize long-term structural trend
# (t_obs_all, trend_r2_all, volatility_1y) over noisy 1-year short-term fluctuations.
_FEATURE_SCALES: Tuple[float, float, float, float, float, float] = (1.0, 0.25, 2.5, 0.7, 0.15, 2.2)


# ---------------------------------------------------------------------------
# Pydantic Data Models
# ---------------------------------------------------------------------------


class DailyBar(BaseModel):
    """Single daily adjusted OHLCV + cash dividend bar."""

    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int = 0
    dividend: float = 0.0


class QuarterlyFinancialRecord(BaseModel):
    """Point-in-time quarterly financial snapshot with explicit public filing date."""

    period_end: str  # YYYY-MM-DD
    filing_date: str  # YYYY-MM-DD (strictly used for filing_date <= t filtering)
    eps: Optional[float] = None  # Standalone quarter diluted EPS
    revenue: Optional[float] = None  # Standalone quarter revenue
    shares: Optional[float] = None  # Common / diluted shares outstanding
    sps: Optional[float] = None  # Standalone quarter revenue per share
    equity: Optional[float] = None  # Stockholders' equity at period_end
    bvps: Optional[float] = None  # Book value per share at period_end


class TickerFundamentalsBundle(BaseModel):
    """Full historical prices, dividends, metadata, and PIT quarterly records for one ticker."""

    symbol: str
    name: str
    market: MarketType
    sector: str
    asset_type: Literal["EQUITY", "ETF", "BOND_ETF", "HIGH_DIV_ETF", "LEVERAGED_ETF"] = "EQUITY"
    business_summary: str = ""
    forward_eps: Optional[float] = None
    forward_eps_growth_pct: Optional[float] = None  # e.g. 25.0 means +25%
    trailing_dividend_yield: Optional[float] = None  # decimal, e.g. 0.052
    bars: List[DailyBar] = Field(default_factory=list)
    quarterly_records: List[QuarterlyFinancialRecord] = Field(default_factory=list)
    fetched_at: str = ""


class ClassificationResult(BaseModel):
    """Result of the Growth Profile Classification Engine."""

    profile: GrowthProfileType
    is_hybrid: bool = False
    is_low_fit: bool = False
    is_short_history: bool = False
    min_centroid_distance: Optional[float] = None
    is_high_dividend: bool = False
    display_label: str
    reason: str


class ValuationResult(BaseModel):
    """Dynamic fair value output with explicit fallback tracking and formula explanation."""

    fair_value: Optional[float] = None
    undervalued_price: Optional[float] = None
    overvalued_price: Optional[float] = None
    margin_band_pct: float = 0.15
    current_price: Optional[float] = None
    premium_discount_pct: Optional[float] = None
    model_name: str = ""
    basis_note: str = ""
    multiple_used: Optional[float] = None
    metric_used: Optional[float] = None
    is_fallback: bool = False


class StockRankingRow(BaseModel):
    """Single row of the Stock Ranking Leaderboard (all 15 SPEC 2.2 fields + valuation)."""

    symbol: str
    name: str
    market: MarketType
    sector: str
    asset_type: str = "EQUITY"
    business_summary: str = ""
    inception_date: Optional[str] = None
    inception_days: Optional[int] = None
    inception_years: Optional[float] = None
    inception_display: str = "—"
    cagr_all: Optional[float] = None
    return_1y: Optional[float] = None
    mdd_all: Optional[float] = None
    mdd_1y: Optional[float] = None
    volatility_1y: Optional[float] = None
    sharpe_1y: Optional[float] = None
    sortino_1y: Optional[float] = None
    t_obs_all: Optional[float] = None
    trend_r2_all: Optional[float] = None
    t_obs_1y: Optional[float] = None
    trend_r2_1y: Optional[float] = None
    growth_profile: GrowthProfileType = "穩定複利型"
    growth_profile_display: str = "穩定複利型"
    is_hybrid: bool = False
    is_low_fit: bool = False
    is_short_history: bool = False
    min_centroid_distance: Optional[float] = None
    is_high_dividend: bool = False
    profile_reason: str = ""
    current_price: Optional[float] = None
    fair_value: Optional[float] = None
    undervalued_price: Optional[float] = None
    overvalued_price: Optional[float] = None
    margin_band_pct: float = 0.15
    premium_discount_pct: Optional[float] = None
    valuation_model_name: str = ""
    valuation_basis_note: str = ""


# ---------------------------------------------------------------------------
# Low-Level Math & Statistical Helpers
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def compute_max_drawdown(closes: np.ndarray) -> Optional[float]:
    """Compute maximum drawdown as a negative decimal (e.g. -0.345 for -34.5%)."""
    if len(closes) < 2:
        return None
    valid = closes[np.isfinite(closes) & (closes > 0)]
    if len(valid) < 2:
        return None
    running_max = np.maximum.accumulate(valid)
    drawdowns = valid / running_max - 1.0
    mdd = float(np.min(drawdowns))
    return mdd if math.isfinite(mdd) else None


def compute_hac_t_obs(closes: np.ndarray) -> Optional[float]:
    """Compute Newey-West HAC t-statistic of daily log-return drift (trend signal-to-noise).

    In log-price space ln(P_t) = a + b*t + e_t, first-differencing yields
    r_t = Delta ln(P_t) = b + eps_t. The Newey-West HAC t-stat on r_t corrects
    for serial correlation & heteroskedasticity, keeping t_obs calibrated to
    standard critical values (e.g. -1.65, +1.8, +2.5).
    """
    if len(closes) < 30:
        return None
    valid = closes[np.isfinite(closes) & (closes > 0)]
    if len(valid) < 30:
        return None
    log_rets = np.diff(np.log(valid))
    n = len(log_rets)
    if n < 20:
        return None
    mean_r = float(np.mean(log_rets))
    u = log_rets - mean_r
    gamma_0 = float(np.dot(u, u) / n)
    if gamma_0 <= 1e-18:
        return 0.0

    # Newey-West (1994) automatic bandwidth L = floor(4 * (n / 100)^(2/9))
    max_lag = max(1, min(int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))), n // 4))
    lrv = gamma_0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(u[lag:], u[:-lag]) / n)
        lrv += 2.0 * weight * gamma_l

    if lrv <= 1e-18:
        lrv = gamma_0
    se = math.sqrt(lrv / n)
    if se <= 1e-18:
        return 0.0
    t_stat = mean_r / se
    return float(t_stat) if math.isfinite(t_stat) else None


def compute_log_price_trend_r2(closes: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """OLS linear regression of ln(Close) on t = 0..n-1.

    Returns (signed_r2, intercept_a, slope_b) where signed_r2 = sign(b) * R^2.
    """
    if len(closes) < 20:
        return None, None, None
    valid = closes[np.isfinite(closes) & (closes > 0)]
    n = len(valid)
    if n < 20:
        return None, None, None

    x = np.arange(n, dtype=np.float64)
    y = np.log(valid)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    if sxx <= 1e-18 or syy <= 1e-18:
        return 0.0, y_mean, 0.0
    sxy = float(np.dot(dx, dy))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    r2 = (sxy * sxy) / (sxx * syy)
    r2 = max(0.0, min(1.0, r2))
    signed_r2 = r2 if slope >= 0 else -r2
    return float(signed_r2), float(intercept), float(slope)


def compute_sharpe_sortino_vol(
    closes: np.ndarray,
    market: MarketType,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute annualized volatility, Sharpe ratio, and Sortino ratio on daily simple returns."""
    if len(closes) < 30:
        return None, None, None
    valid = closes[np.isfinite(closes) & (closes > 0)]
    if len(valid) < 30:
        return None, None, None

    rets = np.diff(valid) / valid[:-1]
    if len(rets) < 20:
        return None, None, None

    rf_annual = 0.015 if market == "TW" else 0.045
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    excess = rets - rf_daily

    std_daily = float(np.std(rets, ddof=1))
    vol_annual = std_daily * math.sqrt(TRADING_DAYS_PER_YEAR) if std_daily > 0 else 0.0

    sharpe: Optional[float] = None
    if std_daily > 1e-12:
        sharpe = float(np.mean(excess) / std_daily * math.sqrt(TRADING_DAYS_PER_YEAR))

    downside = np.minimum(0.0, excess)
    downside_dev = math.sqrt(float(np.mean(downside * downside)))
    sortino: Optional[float] = None
    if downside_dev > 1e-12:
        sortino = float(np.mean(excess) / downside_dev * math.sqrt(TRADING_DAYS_PER_YEAR))

    return (
        vol_annual if math.isfinite(vol_annual) else None,
        sharpe if (sharpe is not None and math.isfinite(sharpe)) else None,
        sortino if (sortino is not None and math.isfinite(sortino)) else None,
    )


def _count_cyclical_drawdowns_5y(closes: np.ndarray) -> Tuple[int, bool]:
    """Check 5-year history for >= 2 distinct drawdowns < -35% and sharp t_obs_1y sign reversal."""
    window = closes[-min(len(closes), 5 * TRADING_DAYS_PER_YEAR) :]
    if len(window) < 260:
        return 0, False

    # Count distinct deep drawdown episodes (< -35%) separated by >= 20% recovery
    peak = window[0]
    in_deep_dd = False
    dd_count = 0
    trough = window[0]
    for p in window[1:]:
        if p > peak:
            peak = p
            if in_deep_dd:
                in_deep_dd = False
                trough = p
        dd = p / peak - 1.0
        if not in_deep_dd and dd < -0.35:
            in_deep_dd = True
            dd_count += 1
            trough = p
        elif in_deep_dd:
            if p < trough:
                trough = p
            elif p >= trough * 1.35:
                # Recovered 35% off trough: reset peak so a second cycle can be detected
                in_deep_dd = False
                peak = p

    # Check sharp 1-year t_obs sign reversal across quarterly checkpoints in past 5Y
    t_vals: List[float] = []
    for end_idx in range(TRADING_DAYS_PER_YEAR, len(window) + 1, 63):
        t_val = compute_hac_t_obs(window[end_idx - TRADING_DAYS_PER_YEAR : end_idx])
        if t_val is not None:
            t_vals.append(t_val)
    has_reversal = bool(t_vals and (max(t_vals) >= 1.2 and min(t_vals) <= -1.2))
    return dd_count, has_reversal


# ---------------------------------------------------------------------------
# Growth Profile Classification Engine (SPEC 3.2)
# ---------------------------------------------------------------------------


def _compute_avg_3y_div_yield(bars: Sequence[DailyBar]) -> Optional[float]:
    """Compute trailing 3-year average annual cash dividend yield from real daily bars."""
    n = len(bars)
    if n < 180:
        return None
    divs = np.array([b.dividend for b in bars], dtype=np.float64)
    cum_divs = np.concatenate(([0.0], np.cumsum(divs)))
    start_idx = max(TRADING_DAYS_PER_YEAR, n - 3 * TRADING_DAYS_PER_YEAR)
    if start_idx >= n:
        # Newer ETF (< 1Y history): skip
        return None
    sample_indices = list(range(start_idx, n, 63))
    if sample_indices[-1] != n - 1:
        sample_indices.append(n - 1)
    dys: List[float] = []
    for idx in sample_indices:
        px = bars[idx].close
        if px <= 0:
            continue
        ttm_d = float(cum_divs[idx + 1] - cum_divs[max(0, idx - TRADING_DAYS_PER_YEAR + 1)])
        if ttm_d > 0:
            dy = ttm_d / px
            if 0.001 <= dy <= 0.30:
                dys.append(dy)
    return float(np.mean(dys)) if dys else None


def classify_growth_profile(
    sector: str,
    t_obs_all: Optional[float],
    trend_r2_all: Optional[float],
    t_obs_1y: Optional[float],
    trend_r2_1y: Optional[float],
    volatility_1y: Optional[float],
    sortino_1y: Optional[float],
    closes_all: np.ndarray,
    asset_type: str = "EQUITY",
    trailing_dividend_yield: Optional[float] = None,
    symbol: str = "",
    market: MarketType = "US",
    avg_3y_div_yield: Optional[float] = None,
    cagr_all: Optional[float] = None,
    mdd_1y: Optional[float] = None,
    history_bars_count: Optional[int] = None,
    bench_vol_1y: Optional[float] = None,
) -> ClassificationResult:
    """Strictly follow 13-tier priority order with 10Y window, bear-market vol denoising & IPO guard."""
    ttm_dy = trailing_dividend_yield or 0.0
    dy_3y = avg_3y_div_yield if avg_3y_div_yield is not None else ttm_dy
    cagr_val = cagr_all if (cagr_all is not None and math.isfinite(cagr_all)) else 0.05
    div_share = dy_3y / max(cagr_val, 0.05)

    # Pure quantitative High-Dividend criteria (market-calibrated, zero hardcoded ticker list):
    # - TW: TTM yield >= 5.0% AND 3Y avg yield >= 4.5%
    # - US: TTM yield >= 3.0% AND 3Y avg yield >= 3.0% AND dividend accounts for >= 25% of CAGR
    if market == "TW":
        meets_high_div_yield = (ttm_dy >= 0.050) and (dy_3y >= 0.045)
    else:
        meets_high_div_yield = (ttm_dy >= 0.030) and (dy_3y >= 0.030) and (div_share >= 0.25)

    is_high_div = (asset_type != "BOND_ETF") and meets_high_div_yield
    is_short_hist = history_bars_count is not None and history_bars_count < 750

    t_all = t_obs_all if t_obs_all is not None else 0.0
    r2_all = trend_r2_all if trend_r2_all is not None else 0.0
    t_1y = t_obs_1y if t_obs_1y is not None else 0.0
    r2_1y = trend_r2_1y if trend_r2_1y is not None else 0.0
    raw_vol_1y = volatility_1y if volatility_1y is not None else 0.25
    # One-sided bear-market volatility denoising: only scale down when market benchmark vol > 20%
    # (never inflate calm-market stock volatility upward).
    if bench_vol_1y is not None and bench_vol_1y > 0.20:
        vol_1y = raw_vol_1y * min(1.0, 0.20 / max(bench_vol_1y, 0.12))
    else:
        vol_1y = raw_vol_1y
    sort_1y = sortino_1y if sortino_1y is not None else 0.0

    # Rule 1: 價值陷阱／結構性衰退型 (checked first; t_1y < 1.0 prevents killing bottom-reversing turnarounds)
    if t_all < -1.65 and r2_all < -0.70 and t_1y < 1.0:
        return ClassificationResult(
            profile="價值陷阱／結構性衰退型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="價值陷阱／結構性衰退型",
            reason=f"近 10 年趨勢顯著向下且近一年未反轉（t_obs_10y={t_all:.2f} < -1.65、R²_10y={r2_all:.2f} < -0.70、t_obs_1y={t_1y:.2f} < 1.0）",
        )

    # Rule 1.5: 債券／固定收益型 (Bond ETFs have distinct rate-driven mean reversion)
    if asset_type == "BOND_ETF":
        return ClassificationResult(
            profile="債券／固定收益型",
            is_hybrid=False,
            is_high_dividend=False,
            display_label="債券／固定收益型",
            reason=f"債券／固定收益型 ETF（{sector}），利率驅動且採 5 年均線回歸估值",
        )

    # Rule 1.6: 槓桿／衍生性商品型 (Leveraged / Inverse / Covered-Call Strategy ETFs -> hide fundamental FV)
    sym_upper_pre = (symbol or "").strip().upper()
    if asset_type == "LEVERAGED_ETF" or sym_upper_pre in LEVERAGED_STRATEGY_ETF_TICKERS:
        return ClassificationResult(
            profile="槓桿／衍生性商品型",
            is_hybrid=False,
            is_high_dividend=False,
            display_label="槓桿／衍生性商品型",
            reason="槓桿／反向／選擇權策略型 ETF，受每日複利波動率耗損或賣出買權上限影響，不適用基本面合理價公式",
        )

    # Rule 2: 景氣循環型 (checked before 高股息型 so one-off cyclical peak dividends stay cyclical)
    sec_lower = (sector or "").lower()
    sym_upper = (symbol or "").strip().upper()
    is_financial_sector = any(kw in sec_lower for kw in FINANCIAL_SECTOR_KEYWORDS)
    is_cyclical_sector = (sym_upper in CYCLICAL_TICKERS) or any(kw in sec_lower for kw in CYCLICAL_SECTOR_KEYWORDS)
    is_asset_light_sector = any(kw in sec_lower for kw in NON_CYCLICAL_ASSET_LIGHT_KEYWORDS)
    dd_count, has_reversal = _count_cyclical_drawdowns_5y(closes_all)
    # Price-pattern cyclicality requires BOTH non-asset-light sector AND sideways/weak long-term trend
    # (prevents high-growth SaaS/AI compounders like PLTR/AMZN/NFLX/SHOP from being misclassified as PBR cyclicals)
    is_price_cyclical = (
        (not is_asset_light_sector)
        and (not is_financial_sector)
        and (dd_count >= 2 and has_reversal)
        and (t_all < 1.5 and r2_all < 0.60)
    )
    if is_cyclical_sector or is_price_cyclical:
        why = (
            f"標的／產業屬於景氣循環領域（{sector}）"
            if is_cyclical_sector
            else f"近 5 年經歷 {dd_count} 次深度回撤（<-35%）且年趨勢 t 值正負劇烈反轉，且近 10 年無單邊複利趨勢（t_obs_10y={t_all:.2f} < 1.5、R²_10y={r2_all:.2f} < 0.60）"
        )
        return ClassificationResult(
            profile="景氣循環型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="景氣循環型",
            reason=why,
        )

    # Rule 2.5: 高股息型 (sustained high cash yield + positive long-term total return trend + controlled risk)
    is_steady_div_risk = (vol_1y < 0.32) and (mdd_1y is None or mdd_1y > -0.30)
    if is_high_div and t_all > 0.5 and r2_all > 0.40 and is_steady_div_risk:
        if market == "TW":
            hd_reason = (
                f"低波動持續高配息且具填息趨勢（近 1 年殖利率 {ttm_dy*100:.2f}% >= 5.0%、"
                f"近 3 年均殖利率 {dy_3y*100:.2f}% >= 4.5%、波動率 {vol_1y*100:.1f}% < 32%，"
                f"且近 10 年 t_obs_10y={t_all:.2f} > 0.5、R²_10y={r2_all:.2f} > 0.40）"
            )
        else:
            hd_reason = (
                f"美股低波動持續高配息且配息佔總報酬比高（近 1 年殖利率 {ttm_dy*100:.2f}% >= 3.0%、"
                f"近 3 年均殖利率 {dy_3y*100:.2f}% >= 3.0%、配息貢獻比 {div_share*100:.0f}% >= 25%、"
                f"波動率 {vol_1y*100:.1f}% < 32%，且近 10 年 t_obs_10y={t_all:.2f} > 0.5、R²_10y={r2_all:.2f} > 0.40）"
            )
        return ClassificationResult(
            profile="高股息型",
            is_hybrid=False,
            is_high_dividend=True,
            display_label="高股息型",
            reason=hd_reason,
        )

    # Rule 2.6: 成熟價值／現金牛型 (Mature profitable cash-cow equities with steady long-term compounding,
    #           meaningful cash dividends, and equity-level volatility — e.g. 3034.TW 聯詠, 1477.TW 聚陽, 2385.TW 群光)
    has_cash_cow_div = (
        (market == "TW" and ttm_dy >= 0.030 and dy_3y >= 0.030)
        or (market == "US" and ttm_dy >= 0.020 and dy_3y >= 0.020)
    )
    not_crashing_1y = (mdd_1y is None) or (mdd_1y > -0.45)
    is_mature_cash_cow = (
        (asset_type == "EQUITY")
        and (not is_financial_sector)
        and (t_all >= 1.0 and r2_all >= 0.65)
        and not_crashing_1y
        and (
            is_high_div
            or (has_cash_cow_div and 0.06 <= cagr_val < 0.20 and vol_1y < 0.40)
        )
    )
    if is_mature_cash_cow:
        return ClassificationResult(
            profile="成熟價值／現金牛型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="成熟價值／現金牛型",
            reason=(
                f"成熟高現金回饋價值龍頭（近 10 年 CAGR={cagr_val*100:+.1f}%、t_obs_10y={t_all:.2f} >= 1.0、"
                f"R²_10y={r2_all:.2f} >= 0.65、近 1 年殖利率 {ttm_dy*100:.2f}%、波動率 {vol_1y*100:.1f}%），"
                f"採 5 年 PE（上限 30x）＋ 3 年趨勢線雙錨估值"
            ),
        )

    # Rule 2.8: 金融／利率敏感型 (Banks / Financial Holdings / Insurers -> valued primarily via PBR)
    if is_financial_sector:
        return ClassificationResult(
            profile="金融／利率敏感型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="金融／利率敏感型",
            reason=f"金融／銀行／金控產業（{sector}），資產負債表驅動且受利率週期影響，採 5 年 PBR 估值",
        )

    # Rule 3: 題材脈衝型
    if t_1y > 2.5 and r2_1y > 0.70 and t_all < 1.0:
        return ClassificationResult(
            profile="題材脈衝型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="題材脈衝型",
            reason=f"短強長弱（近 1 年 t={t_1y:.2f} > 2.5、R²={r2_1y:.2f} > 0.70，但近 10 年 t_obs_10y={t_all:.2f} < 1.0）",
        )

    # Rule 4: 高爆發成長型 (2x2 Matrix: controlled volatility < 40% + high CAGR >= 20% + strong linear trend)
    if t_all >= 2.0 and r2_all >= 0.65 and cagr_val >= 0.20 and vol_1y < 0.40:
        return ClassificationResult(
            profile="高爆發成長型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="高爆發成長型",
            reason=(
                f"波動受控且超高速複利（近 10 年 CAGR={cagr_val*100:+.1f}% >= 20%、t_obs_10y={t_all:.2f} >= 2.0、"
                f"R²_10y={r2_all:.2f} >= 0.65、波動率={vol_1y*100:.1f}% < 40%）"
            ),
        )

    # Rule 5: 穩定複利型 (2x2 Matrix: controlled volatility < 40% + steady long-term trend + Sortino > 1.5 + >= 3Y history)
    if t_all >= 1.8 and r2_all > 0.75 and sort_1y > 1.5 and vol_1y < 0.40 and (not is_short_hist):
        return ClassificationResult(
            profile="穩定複利型",
            is_hybrid=False,
            is_short_history=is_short_hist,
            is_high_dividend=is_high_div,
            display_label="穩定複利型",
            reason=(
                f"長期複利斜率穩健且波動受控（t_obs_10y={t_all:.2f} >= 1.8、R²_10y={r2_all:.2f} > 0.75、"
                f"Sortino={sort_1y:.2f} > 1.5、波動率={vol_1y*100:.1f}% < 40%）"
            ),
        )

    # Rule 5.5: 高波動成長型 (High annualized volatility >= 40% + positive long-term growth)
    if vol_1y >= 0.40 and (cagr_val >= 0.10 or t_all >= 1.2) and r2_all > 0.25:
        return ClassificationResult(
            profile="高波動成長型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="高波動成長型",
            reason=(
                f"高波動伴隨長期正向成長（近 1 年波動率={vol_1y*100:.1f}% >= 40%，"
                f"且近 10 年 CAGR={cagr_val*100:+.1f}%、t_obs_10y={t_all:.2f}、R²_10y={r2_all:.2f}）"
            ),
        )

    # Rule 6: 防禦牛皮型
    if 0.5 <= t_all <= 1.5 and r2_all > 0.80 and vol_1y < 0.15:
        return ClassificationResult(
            profile="防禦牛皮型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="防禦牛皮型",
            reason=f"低波動穩步緩升（t_obs_10y={t_all:.2f} 介於 0.5~1.5、R²_10y={r2_all:.2f} > 0.80、波動率={vol_1y*100:.1f}% < 15%）",
        )

    # Rule 6.5: 區間盤整／無趨勢型 (Long-term sideways / range-bound without clear directional slope)
    if abs(t_all) <= 0.6 and abs(r2_all) <= 0.25 and vol_1y < 0.40:
        return ClassificationResult(
            profile="區間盤整／無趨勢型",
            is_hybrid=False,
            is_high_dividend=is_high_div,
            display_label="區間盤整／無趨勢型",
            reason=f"長期橫盤無顯著多空斜率（abs(t_obs_10y)={abs(t_all):.2f} <= 0.6、abs(R²_10y)={abs(r2_all):.2f} <= 0.25、波動率={vol_1y*100:.1f}% < 40%）",
        )

    # Fallback: Nearest Euclidean distance among the 6 canonical centroids -> mark 混合特徵
    vec = (t_all, r2_all, t_1y, r2_1y, vol_1y, sort_1y)
    scored_profiles: List[Tuple[float, GrowthProfileType]] = []
    for prof, centroid in _PROFILE_CENTROIDS.items():
        dist = math.sqrt(
            sum(((v - c) / s) ** 2 for v, c, s in zip(vec, centroid, _FEATURE_SCALES))
        )
        if asset_type == "BOND_ETF" and prof == "防禦牛皮型":
            dist *= 0.65
        scored_profiles.append((dist, prof))

    scored_profiles.sort(key=lambda item: item[0])
    best_dist, best_profile = scored_profiles[0]
    second_dist, second_profile = scored_profiles[1]

    # Identify the exact strict criteria of `best_profile` that were not met
    missed: List[str] = []
    if best_profile == "穩定複利型":
        if is_short_hist:
            missed.append("上市樣本未滿 3 年（< 750 交易日）")
        if not (t_all >= 1.8):
            missed.append(f"t_obs_all={t_all:.2f} 未達 >= 1.8")
        if not (r2_all > 0.75):
            missed.append(f"trend_r2_all={r2_all:.2f} 未達 > 0.75")
        if not (sort_1y > 1.5):
            missed.append(f"sortino_1y={sort_1y:.2f} 未達 > 1.5")
        if not (vol_1y < 0.40):
            missed.append(f"volatility_1y={vol_1y*100:.1f}% 未低於 < 40%")
    elif best_profile == "高爆發成長型":
        if not (cagr_val >= 0.20):
            missed.append(f"CAGR={cagr_val*100:+.1f}% 未達 >= 20%")
        if not (t_all >= 2.0):
            missed.append(f"t_obs_all={t_all:.2f} 未達 >= 2.0")
        if not (r2_all >= 0.65):
            missed.append(f"trend_r2_all={r2_all:.2f} 未達 >= 0.65")
        if not (vol_1y < 0.40):
            missed.append(f"volatility_1y={vol_1y*100:.1f}% 未低於 < 40%")
    elif best_profile == "高波動成長型":
        if not (vol_1y >= 0.40):
            missed.append(f"volatility_1y={vol_1y*100:.1f}% 未達 >= 40%")
        if not (cagr_val >= 0.10 or t_all >= 1.2):
            missed.append(f"CAGR={cagr_val*100:+.1f}% 且 t_obs_all={t_all:.2f} 偏低")
        if not (r2_all > 0.25):
            missed.append(f"trend_r2_all={r2_all:.2f} 未達 > 0.25")
    elif best_profile == "成熟價值／現金牛型":
        if not (t_all >= 1.0):
            missed.append(f"t_obs_all={t_all:.2f} 未達 >= 1.0")
        if not (r2_all >= 0.65):
            missed.append(f"trend_r2_all={r2_all:.2f} 未達 >= 0.65")
        if mdd_1y is not None and mdd_1y <= -0.45:
            missed.append(f"近 1 年回撤 mdd_1y={mdd_1y*100:.1f}% 過深（<= -45%）")
        if not (is_high_div or has_cash_cow_div):
            missed.append(f"近 1 年殖利率 {ttm_dy*100:.2f}% 未達現金牛門檻")
    elif best_profile == "題材脈衝型":
        if not (t_1y > 2.5):
            missed.append(f"t_obs_1y={t_1y:.2f} 未達 > 2.5")
        if not (r2_1y > 0.70):
            missed.append(f"trend_r2_1y={r2_1y:.2f} 未達 > 0.70")
        if not (t_all < 1.0):
            missed.append(f"t_obs_all={t_all:.2f} 未低於 < 1.0")
    elif best_profile == "防禦牛皮型":
        if not (0.5 <= t_all <= 1.5):
            missed.append(f"t_obs_all={t_all:.2f} 未落於 0.5~1.5")
        if not (r2_all > 0.80):
            missed.append(f"trend_r2_all={r2_all:.2f} 未達 > 0.80")
        if not (vol_1y < 0.15):
            missed.append(f"volatility_1y={vol_1y*100:.1f}% 未低於 < 15%")
    elif best_profile == "區間盤整／無趨勢型":
        if not (abs(t_all) <= 0.6):
            missed.append(f"|t_obs_all|={abs(t_all):.2f} 超過 0.6")
        if not (abs(r2_all) <= 0.25):
            missed.append(f"|trend_r2_all|={abs(r2_all):.2f} 超過 0.25")
        if not (vol_1y < 0.40):
            missed.append(f"volatility_1y={vol_1y*100:.1f}% 未低於 < 40%")
    elif best_profile == "景氣循環型":
        missed.append(f"產業（{sector}）非典型循環產業，且近 5 年深回撤反轉次數不足（dd={dd_count}）")
    elif best_profile == "價值陷阱／結構性衰退型":
        if not (t_all < -1.65):
            missed.append(f"t_obs_all={t_all:.2f} 未低於 < -1.65")
        if not (r2_all < -0.70):
            missed.append(f"trend_r2_all={r2_all:.2f} 未低於 < -0.70")

    missed_text = "、".join(missed) if missed else "部分複合條件未同時達標"
    is_low_fit = best_dist > LOW_FIT_DISTANCE_THRESHOLD
    disp_label = (
        f"{best_profile}（非典型低擬合）" if is_low_fit else f"{best_profile}（混合特徵）"
    )
    low_fit_suffix = (
        f"；⚠️ 最小距離 D={best_dist:.2f} > {LOW_FIT_DISTANCE_THRESHOLD:.1f}（非典型低擬合，合理價僅供參考）"
        if is_low_fit
        else ""
    )

    return ClassificationResult(
        profile=best_profile,
        is_hybrid=True,
        is_low_fit=is_low_fit,
        is_short_history=is_short_hist,
        min_centroid_distance=round(best_dist, 2),
        is_high_dividend=is_high_div,
        display_label=disp_label,
        reason=(
            f"未完全命中純「{best_profile}」門檻（未符合：{missed_text}）；"
            f"改採 6 維標準化歐氏距離，最接近「{best_profile}」（D={best_dist:.2f}，次近為「{second_profile}」D={second_dist:.2f}）{low_fit_suffix}"
        ),
    )


# ---------------------------------------------------------------------------
# Point-in-Time Financial Snapshot & Rolling 5Y Multiples Helpers
# ---------------------------------------------------------------------------


def _pit_ttm_metrics_as_of(
    records: Sequence[QuarterlyFinancialRecord],
    as_of_date: str,
) -> Dict[str, Optional[float]]:
    """Strictly filter records by `filing_date <= as_of_date` and compute TTM EPS, TTM SPS, Rev YoY%, latest BVPS."""
    eligible = [r for r in records if r.filing_date <= as_of_date and r.period_end <= as_of_date]
    if not eligible:
        return {"ttm_eps": None, "ttm_sps": None, "rev_yoy_pct": None, "bvps": None}

    eligible.sort(key=lambda r: r.period_end)

    # Deduplicate by period_end keeping latest filed amendment <= as_of_date
    by_pe: Dict[str, QuarterlyFinancialRecord] = {}
    for rec in eligible:
        prev = by_pe.get(rec.period_end)
        if prev is None or rec.filing_date >= prev.filing_date:
            by_pe[rec.period_end] = rec
    ordered = [by_pe[k] for k in sorted(by_pe.keys())]

    # Latest BVPS
    bvps: Optional[float] = None
    for rec in reversed(ordered):
        if rec.bvps is not None and rec.bvps > 0:
            bvps = rec.bvps
            break

    # TTM EPS (sum of latest 4 standalone quarters)
    eps_qs = [r.eps for r in ordered if r.eps is not None]
    ttm_eps = float(sum(eps_qs[-4:])) if len(eps_qs) >= 4 else (
        float(sum(eps_qs) * (4.0 / len(eps_qs))) if len(eps_qs) >= 2 else None
    )

    # TTM SPS (sum of latest 4 standalone quarters)
    sps_qs = [r.sps for r in ordered if r.sps is not None and r.sps > 0]
    ttm_sps = float(sum(sps_qs[-4:])) if len(sps_qs) >= 4 else (
        float(sum(sps_qs) * (4.0 / len(sps_qs))) if len(sps_qs) >= 2 else None
    )

    # TTM Revenue YoY % (latest 4Q vs prior 4Q)
    rev_qs = [r.revenue for r in ordered if r.revenue is not None and r.revenue > 0]
    rev_yoy_pct: Optional[float] = None
    if len(rev_qs) >= 8:
        curr_4q = sum(rev_qs[-4:])
        prev_4q = sum(rev_qs[-8:-4])
        if prev_4q > 0:
            rev_yoy_pct = ((curr_4q / prev_4q) - 1.0) * 100.0
    elif len(rev_qs) >= 5:
        # Fallback: latest quarter vs same quarter last year
        if rev_qs[-5] > 0:
            rev_yoy_pct = ((rev_qs[-1] / rev_qs[-5]) - 1.0) * 100.0

    return {
        "ttm_eps": ttm_eps,
        "ttm_sps": ttm_sps,
        "rev_yoy_pct": rev_yoy_pct,
        "bvps": bvps,
    }


def _compute_smooth_ttm_dividend(bars: Sequence[DailyBar], end_idx: Optional[int] = None) -> float:
    """Compute trailing 1-year cash dividend immune to annual ex-dividend date shifts (O(1) slice-free).

    Taiwan stocks pay once per year; if ex-date shifts 1 week earlier from one year to
    the next, a naive 252-day sum double-counts 2 annual dividends (or drops to 0 the
    next year). Scans at most ~275 trading bars backwards with zero list allocations.
    """
    last_i = (len(bars) - 1) if end_idx is None else end_idx
    if last_i < 119:
        return 0.0

    # Fast integer-index scan (~252 trading days ~= 365 calendar days; 275 ~= 400 calendar days)
    start_365 = max(0, last_i - 255)
    start_400 = max(0, last_i - 280)

    div_365: List[Tuple[int, float]] = []
    div_400: List[Tuple[int, float]] = []
    for i in range(last_i, start_400 - 1, -1):
        d_val = bars[i].dividend
        if d_val > 0.0:
            div_400.append((i, d_val))
            if i >= start_365:
                div_365.append((i, d_val))

    if not div_365:
        if len(div_400) == 1:
            return float(div_400[0][1])
        return 0.0

    # Annual payer whose ex-date shifted slightly earlier (2 payouts >= 200 trading days apart inside 255d):
    if len(div_365) == 2 and (div_365[0][0] - div_365[1][0]) >= 200:
        return float(div_365[0][1])

    return float(sum(v for _, v in div_365))


def _compute_log_trend_midpoint(closes_window: np.ndarray) -> Optional[float]:
    """Compute exp(a + b * (n - 1)) on a window of daily closes."""
    valid = closes_window[np.isfinite(closes_window) & (closes_window > 0)]
    if len(valid) < 30:
        return None
    _, a, b = compute_log_price_trend_r2(valid)
    if a is None or b is None:
        return None
    val = math.exp(a + b * (len(valid) - 1))
    return float(val) if math.isfinite(val) and val > 0 else None


def _compute_bond_regime_midpoint(closes_up_to_t: np.ndarray) -> Optional[float]:
    """Compute rate-regime-adaptive midpoint for Bond ETFs.

    - Ultra-short T-bill ETFs (annualized vol < 3%, e.g. SGOV / 00864B): accrue interest
      monotonically every day, so a 1Y log-price trendline tracks the current yield curve
      without lagging behind like a trailing SMA.
    - Duration bond ETFs (e.g. TLT): 50% 1Y SMA + 50% 2Y log-price trendline.
    """
    valid = closes_up_to_t[np.isfinite(closes_up_to_t) & (closes_up_to_t > 0)]
    if len(valid) < 30:
        return None
    recent_1y = valid[-min(len(valid), TRADING_DAYS_PER_YEAR) :]
    if len(recent_1y) >= 30:
        rets = np.diff(recent_1y) / recent_1y[:-1]
        vol_1y = float(np.std(rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        if vol_1y < 0.03:
            tr_1y = _compute_log_trend_midpoint(recent_1y)
            if tr_1y is not None and math.isfinite(tr_1y) and tr_1y > 0:
                return tr_1y

    sma_1y = float(np.mean(recent_1y))
    tr_2y = _compute_log_trend_midpoint(valid[-min(len(valid), 2 * TRADING_DAYS_PER_YEAR) :])
    if tr_2y is not None and math.isfinite(tr_2y) and tr_2y > 0:
        return 0.5 * sma_1y + 0.5 * tr_2y
    return sma_1y


def _compute_linear_ma_midpoint(closes_5y: np.ndarray) -> Optional[float]:
    """Compute 5-year price linear regression / moving-average midpoint."""
    valid = closes_5y[np.isfinite(closes_5y) & (closes_5y > 0)]
    if len(valid) < 30:
        return None
    x = np.arange(len(valid), dtype=np.float64)
    slope, intercept = np.polyfit(x, valid, 1)
    pred = float(intercept + slope * (len(valid) - 1))
    if not math.isfinite(pred) or pred <= 0:
        return float(np.mean(valid))
    return pred


def _compute_historical_multiples_pit(
    bars_up_to_t: Sequence[DailyBar],
    records: Sequence[QuarterlyFinancialRecord],
    as_of_date: str,
    current_bvps: Optional[float] = None,
) -> Dict[str, List[float]]:
    """Compute rolling historical PE, PBR, PSR (5Y) and de-biased dividend yield (3Y) strictly <= as_of_date."""
    window = bars_up_to_t[-min(len(bars_up_to_t), 5 * TRADING_DAYS_PER_YEAR) :]
    if len(window) < 20:
        return {"pe": [], "pbr": [], "psr": [], "div_yield": []}

    pe_list: List[float] = []
    pbr_list: List[float] = []
    psr_list: List[float] = []
    dy_list: List[float] = []

    total_len = len(bars_up_to_t)
    start_offset = total_len - len(window)
    dy_start_abs = max(120, total_len - 3 * TRADING_DAYS_PER_YEAR)

    # Precompute cumulative reverse dividend factor ONLY over the last 3 years (<= 760 bars, O(760))
    # to undo yfinance auto_adjust=True dividend shrinkage when computing historical cash yields.
    rev_div_map: Dict[int, float] = {}
    acc = 1.0
    for k in range(total_len - 1, dy_start_abs - 1, -1):
        rev_div_map[k] = acc
        d_k = bars_up_to_t[k].dividend
        c_k = bars_up_to_t[k].close
        if d_k > 0.0 and c_k > 0.0:
            acc *= 1.0 + min(0.25, d_k / (c_k * acc))

    # Anchor monthly sampling to fixed absolute bar indices (abs_idx % 21 == 0) so daily
    # backtests (step_days=1) don't shift the 21-day grid back and forth and cause sawtooth jitter.
    first_aligned_rel = (21 - (start_offset % 21)) % 21
    sample_indices = list(range(first_aligned_rel, len(window), 21))
    if not sample_indices or sample_indices[-1] != len(window) - 1:
        sample_indices.append(len(window) - 1)

    for rel_idx in sample_indices:
        abs_idx = start_offset + rel_idx
        bar = bars_up_to_t[abs_idx]
        if bar.close <= 0:
            continue

        # De-biased trailing 1Y cash dividend yield over past 3 years (strictly <= bar.date)
        if abs_idx >= dy_start_abs:
            ttm_div = _compute_smooth_ttm_dividend(bars_up_to_t, end_idx=abs_idx)
            unadj_px = bar.close * rev_div_map.get(abs_idx, 1.0)
            if ttm_div > 0 and unadj_px > 0:
                dy = ttm_div / unadj_px
                if 0.002 <= dy <= 0.25:
                    dy_list.append(dy)

        if records:
            snap = _pit_ttm_metrics_as_of(records, bar.date)
            if snap["ttm_eps"] is not None and snap["ttm_eps"] > 0:
                pe = bar.close / snap["ttm_eps"]
                if 2.0 <= pe <= 150.0:
                    pe_list.append(pe)
            if snap["bvps"] is not None and snap["bvps"] > 0:
                # Guard M&A / recapitalization structural BVPS regime shifts (e.g. AMD+Xilinx 5.8x BVPS jump):
                # only compare PBR across quarters in the same book-value regime (within 0.45x..2.2x of current BVPS).
                bvps_comparable = True
                if current_bvps is not None and current_bvps > 0:
                    ratio_bv = current_bvps / snap["bvps"]
                    if ratio_bv > 2.2 or ratio_bv < 0.45:
                        bvps_comparable = False
                if bvps_comparable:
                    pbr = bar.close / snap["bvps"]
                    if 0.2 <= pbr <= 40.0:
                        pbr_list.append(pbr)
            if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0:
                psr = bar.close / snap["ttm_sps"]
                if 0.1 <= psr <= 60.0:
                    psr_list.append(psr)

    return {"pe": pe_list, "pbr": pbr_list, "psr": psr_list, "div_yield": dy_list}


# ---------------------------------------------------------------------------
# Dynamic Fair Value Engine (SPEC 3.3)
# ---------------------------------------------------------------------------


def compute_dynamic_fair_value(
    profile: GrowthProfileType,
    asset_type: str,
    bars_up_to_t: Sequence[DailyBar],
    records: Sequence[QuarterlyFinancialRecord],
    as_of_date: str,
    forward_eps: Optional[float] = None,
    forward_eps_growth_pct: Optional[float] = None,
    allow_forward_estimates: bool = False,
) -> ValuationResult:
    """Compute dynamic fair value strictly using data <= as_of_date, with full fallback logic.

    Parameters
    ----------
    allow_forward_estimates:
        Must be False during historical backtests to prevent look-ahead bias!
        Only True when evaluating today's live fair value.
    """
    if not bars_up_to_t:
        return ValuationResult(model_name="無資料", basis_note="缺少歷史價格資料")

    current_price = float(bars_up_to_t[-1].close)
    closes_5y = np.array(
        [b.close for b in bars_up_to_t[-min(len(bars_up_to_t), 5 * TRADING_DAYS_PER_YEAR) :]],
        dtype=np.float64,
    )
    closes_3y = closes_5y[-min(len(closes_5y), 3 * TRADING_DAYS_PER_YEAR) :]
    trend_3y = _compute_log_trend_midpoint(closes_3y)
    trend_5y = _compute_log_trend_midpoint(closes_5y)
    snap = _pit_ttm_metrics_as_of(records, as_of_date) if records else {
        "ttm_eps": None,
        "ttm_sps": None,
        "rev_yoy_pct": None,
        "bvps": None,
    }
    multiples = _compute_historical_multiples_pit(
        bars_up_to_t, records, as_of_date, current_bvps=snap["bvps"]
    )
    # Depressed near-zero EPS guard: if implied P/E > 120x (e.g. INTC $0.01, GE $0.03),
    # treat PE as distorted and fall back seamlessly to PSR / Trendline instead of collapsing FV.
    eps_usable = (
        snap["ttm_eps"] is not None
        and snap["ttm_eps"] > 0
        and (current_price / snap["ttm_eps"]) <= 120.0
    )

    # Smooth calendar-based trailing 1Y cash dividend strictly <= as_of_date (immune to ex-date shifts),
    # plus 3-year average annual cash dividend to dampen one-time cyclical windfall/cut spikes (e.g. 3034.TW 2022).
    ttm_div = _compute_smooth_ttm_dividend(bars_up_to_t)
    eff_div = ttm_div
    if ttm_div > 0 and len(bars_up_to_t) >= 2 * TRADING_DAYS_PER_YEAR:
        hist_divs = [ttm_div]
        for yrs_back in (1, 2):
            idx_back = len(bars_up_to_t) - 1 - yrs_back * TRADING_DAYS_PER_YEAR
            if idx_back >= 120:
                d_prev = _compute_smooth_ttm_dividend(bars_up_to_t, end_idx=idx_back)
                if d_prev > 0:
                    hist_divs.append(d_prev)
        if len(hist_divs) >= 2:
            avg_div = float(np.mean(hist_divs))
            # If latest annual payout jumped > 1.5x or plunged < 0.65x vs 3Y average, blend 50/50
            # with 3Y average so one-off windfalls don't explode fair value.
            if avg_div > 0 and (ttm_div > avg_div * 1.5 or ttm_div < avg_div * 0.65):
                eff_div = 0.5 * ttm_div + 0.5 * avg_div

    band = get_profile_margin_band(profile)
    # Asset-light check: BVPS < 15% of price (implied PBR > 6.7x) -> skip PBR in Sideways / Value Trap
    is_asset_light_bvps = (
        snap["bvps"] is not None
        and snap["bvps"] > 0
        and current_price > 0
        and (snap["bvps"] / current_price) < 0.15
    )

    def _finalize(
        fv: Optional[float],
        model_name: str,
        basis_note: str,
        multiple_used: Optional[float] = None,
        metric_used: Optional[float] = None,
        is_fallback: bool = False,
    ) -> ValuationResult:
        if fv is None or not math.isfinite(fv) or fv <= 0:
            # Ultimate deterministic fallback: 5-year log-price trendline midpoint
            trend_fv = _compute_log_trend_midpoint(closes_5y) or current_price
            fv = trend_fv
            is_fallback = True
            model_name = "5 年對數趨勢線中軸（最終降級）"
            basis_note = f"財報欄位不足，降級採用 5 年對數價格線性回歸中軸 ({trend_fv:.2f})"

        fv_r = round(fv, 2)
        prem_disc = (current_price / fv_r - 1.0) if fv_r > 0 else None
        return ValuationResult(
            fair_value=fv_r,
            undervalued_price=round(fv_r * (1.0 - band), 2),
            overvalued_price=round(fv_r * (1.0 + band), 2),
            margin_band_pct=band,
            current_price=round(current_price, 2),
            premium_discount_pct=prem_disc,
            model_name=model_name,
            basis_note=basis_note,
            multiple_used=round(multiple_used, 2) if multiple_used is not None else None,
            metric_used=round(metric_used, 2) if metric_used is not None else None,
            is_fallback=is_fallback,
        )

    # 0A-0. 槓桿／衍生性商品型 (Do NOT fabricate a fundamental fair value)
    if profile == "槓桿／衍生性商品型" or asset_type == "LEVERAGED_ETF":
        return ValuationResult(
            fair_value=None,
            undervalued_price=None,
            overvalued_price=None,
            current_price=round(current_price, 2),
            premium_discount_pct=None,
            model_name="不適用基本面合理價（槓桿／衍生性商品）",
            basis_note="槓桿／反向／選擇權策略型 ETF 受每日波動耗損或賣出買權上限影響，不適用基本面合理價公式",
            is_fallback=False,
        )

    # 0A-1. 區間盤整／無趨勢型 (Conservative box mean-reversion; skip PBR for asset-light stocks where BVPS/P < 15%)
    if profile == "區間盤整／無趨勢型":
        sma_3y = float(np.mean(closes_3y)) if len(closes_3y) >= 30 else current_price
        if (not is_asset_light_bvps) and snap["bvps"] is not None and snap["bvps"] > 0 and len(multiples["pbr"]) >= 4:
            med_pbr = min(10.0, float(np.median(multiples["pbr"])))
            pbr_fv = snap["bvps"] * med_pbr
            fv = 0.5 * pbr_fv + 0.5 * sma_3y
            return _finalize(
                fv,
                model_name="區間盤整保守雙錨（50% 5 年 PBR ＋ 50% 3 年均線中軸）",
                basis_note=f"50% 淨值錨 [BVPS ({snap['bvps']:.2f}) × 5 年 PBR ({med_pbr:.2f}x) = {pbr_fv:.2f}] ＋ 50% 3 年均線中軸 ({sma_3y:.2f})",
                multiple_used=med_pbr,
                metric_used=snap["bvps"],
            )
        if eps_usable and multiples["pe"]:
            med_pe = min(20.0, float(np.median(multiples["pe"])))
            pe_fv = snap["ttm_eps"] * med_pe
            fv = 0.5 * pe_fv + 0.5 * sma_3y
            return _finalize(
                fv,
                model_name="區間盤整保守雙錨（50% 5 年 PE ＋ 50% 3 年均線中軸）",
                basis_note=(
                    f"{'輕資產股跳過 PBR，改採 ' if is_asset_light_bvps else ''}"
                    f"50% 盈餘錨 [TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE ({med_pe:.1f}x) = {pe_fv:.2f}] ＋ 50% 3 年均線中軸 ({sma_3y:.2f})"
                ),
                multiple_used=med_pe,
                metric_used=snap["ttm_eps"],
            )
        if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
            med_psr = min(10.0, float(np.median(multiples["psr"])))
            psr_fv = snap["ttm_sps"] * med_psr
            fv = 0.5 * psr_fv + 0.5 * sma_3y
            return _finalize(
                fv,
                model_name="區間盤整輕資產降級（50% 5 年 PSR ＋ 50% 3 年均線中軸）",
                basis_note=f"輕資產／缺 PE，降級採用 50% 營收錨 [TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR ({med_psr:.2f}x) = {psr_fv:.2f}] ＋ 50% 3 年均線中軸 ({sma_3y:.2f})",
                multiple_used=med_psr,
                metric_used=snap["ttm_sps"],
                is_fallback=True,
            )
        return _finalize(
            sma_3y,
            model_name="3 年箱型均線中軸（區間盤整降級）",
            basis_note=f"長期橫盤無趨勢且缺少完整財報倍數，採過去 3 年移動平均中軸 ({sma_3y:.2f})",
            is_fallback=True,
        )

    # 0A. 債券／固定收益型 (Rate-regime-adaptive 50% 1Y SMA + 50% 2Y Log-Trendline)
    if profile == "債券／固定收益型":
        fv = _compute_bond_regime_midpoint(closes_5y)
        return _finalize(
            fv,
            model_name="債券 ETF 利率適應雙錨估值（1年均線＋2年趨勢線）",
            basis_note=f"債券／固定收益型 ETF 採用 50% 1 年移動平均 ＋ 50% 2 年對數趨勢線中軸 ({fv:.2f})" if fv else "",
        )

    # 0B. 金融／利率敏感型 (50% 5Y PBR Median + 50% 3Y Log-Trendline; avoids TW missing-BVPS sawtooth)
    if profile == "金融／利率敏感型":
        if snap["bvps"] is not None and snap["bvps"] > 0 and multiples["pbr"]:
            med_pbr = float(np.median(multiples["pbr"]))
            pbr_fv = snap["bvps"] * med_pbr
            fv = (0.5 * pbr_fv + 0.5 * trend_3y) if trend_3y is not None else pbr_fv
            return _finalize(
                fv,
                model_name="金融股雙錨估值（50% 5 年 PBR ＋ 50% 3 年趨勢線）",
                basis_note=(
                    f"50% 淨值錨 [BVPS ({snap['bvps']:.2f}) × 5 年 PBR ({med_pbr:.2f}x) = {pbr_fv:.2f}] "
                    f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                    if trend_3y is not None
                    else f"最新 BVPS ({snap['bvps']:.2f}) × 5 年 PBR 中位數 ({med_pbr:.2f}x)"
                ),
                multiple_used=med_pbr,
                metric_used=snap["bvps"],
            )
        if eff_div > 0 and multiples["div_yield"]:
            med_dy = float(np.median(multiples["div_yield"]))
            if med_dy > 0.005:
                dy_fv = eff_div / med_dy
                fv = (0.5 * dy_fv + 0.5 * trend_3y) if trend_3y is not None else dy_fv
                return _finalize(
                    fv,
                    model_name="金融股雙錨降級（50% 修正殖利率 ＋ 50% 3 年趨勢線）",
                    basis_note=(
                        f"缺少歷史 BVPS，降級採用 50% 修正殖利率 [{eff_div:.2f} ÷ {med_dy*100:.2f}% = {dy_fv:.2f}] "
                        f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                        if trend_3y is not None
                        else f"平滑年股利 ({eff_div:.2f}) ÷ 3 年殖利率中位數 ({med_dy*100:.2f}%)"
                    ),
                    multiple_used=med_dy * 100.0,
                    metric_used=eff_div,
                    is_fallback=True,
                )
        fv = trend_3y or trend_5y
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（金融股降級替代）",
            basis_note="缺少有效歷史 BVPS，降級採用 3 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 0C. 高波動成長型 (50% 5Y PE median capped 50x + 50% 3Y Log-Trendline)
    if profile == "高波動成長型":
        if asset_type in ("ETF", "HIGH_DIV_ETF", "BOND_ETF"):
            fv = trend_3y or trend_5y
            return _finalize(
                fv,
                model_name="ETF 3 年對數趨勢線中軸",
                basis_note="ETF 採用過去 3 年對數價格線性回歸中軸",
                is_fallback=True,
            )
        if eps_usable and multiples["pe"]:
            med_pe = min(50.0, float(np.median(multiples["pe"])))
            pe_fv = snap["ttm_eps"] * med_pe
            fv = (0.5 * pe_fv + 0.5 * trend_3y) if trend_3y is not None else pe_fv
            return _finalize(
                fv,
                model_name="高波動成長雙錨估值（50% 5 年 PE 上限 50x ＋ 50% 3 年趨勢線）",
                basis_note=(
                    f"50% 基本面 [TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE ({med_pe:.1f}x) = {pe_fv:.2f}] "
                    f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                    if trend_3y is not None
                    else f"TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE 中位數 ({med_pe:.1f}x，上限 50x)"
                ),
                multiple_used=med_pe,
                metric_used=snap["ttm_eps"],
            )
        if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
            med_psr = float(np.median(multiples["psr"]))
            psr_fv = snap["ttm_sps"] * med_psr
            fv = (0.5 * psr_fv + 0.5 * trend_3y) if trend_3y is not None else psr_fv
            return _finalize(
                fv,
                model_name="高波動成長 5 年 PSR ＋ 趨勢線（EPS<=0 降級）",
                basis_note=f"TTM EPS <= 0，切換至 TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR ({med_psr:.2f}x) 與 3 年趨勢線折衷",
                multiple_used=med_psr,
                metric_used=snap["ttm_sps"],
                is_fallback=True,
            )
        fv = trend_3y or trend_5y
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（降級替代）",
            basis_note="缺少有效 EPS 與 SPS 財報，降級採用 3 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 0D. 成熟價值／現金牛型 (50% 5Y PE median capped 30x + 50% 3Y Log-Trendline; fallback: de-biased div yield + trend)
    if profile == "成熟價值／現金牛型":
        if eps_usable and multiples["pe"]:
            med_pe = min(30.0, float(np.median(multiples["pe"])))
            pe_fv = snap["ttm_eps"] * med_pe
            fv = (0.5 * pe_fv + 0.5 * trend_3y) if trend_3y is not None else pe_fv
            return _finalize(
                fv,
                model_name="成熟價值雙錨估值（50% 5 年 PE 上限 30x ＋ 50% 3 年趨勢線）",
                basis_note=(
                    f"50% 盈餘錨 [TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE ({med_pe:.1f}x，上限 30x) = {pe_fv:.2f}] "
                    f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                    if trend_3y is not None
                    else f"TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE 中位數 ({med_pe:.1f}x，上限 30x)"
                ),
                multiple_used=med_pe,
                metric_used=snap["ttm_eps"],
            )
        if eff_div > 0 and multiples["div_yield"]:
            med_dy = float(np.median(multiples["div_yield"]))
            if med_dy > 0.005:
                dy_fv = eff_div / med_dy
                fv = (0.5 * dy_fv + 0.5 * trend_3y) if trend_3y is not None else dy_fv
                return _finalize(
                    fv,
                    model_name="成熟價值殖利率降級（50% 修正殖利率 ＋ 50% 3 年趨勢線）",
                    basis_note=(
                        f"缺少完整歷史 PE，降級採用 50% 修正殖利率 [{eff_div:.2f} ÷ {med_dy*100:.2f}% = {dy_fv:.2f}] "
                        f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                        if trend_3y is not None
                        else f"平滑年股利 ({eff_div:.2f}) ÷ 3 年殖利率中位數 ({med_dy*100:.2f}%)"
                    ),
                    multiple_used=med_dy * 100.0,
                    metric_used=eff_div,
                    is_fallback=True,
                )
        fv = trend_3y or trend_5y
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（成熟價值降級替代）",
            basis_note="缺少有效 PE 與配息歷史，降級採用 3 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 0. 高股息型 (50% 修正後 3 年殖利率中位數法 ＋ 50% 3 年對數趨勢線)
    if profile == "高股息型":
        if eff_div > 0 and multiples["div_yield"]:
            med_dy = float(np.median(multiples["div_yield"]))
            if med_dy > 0.005:
                dy_fv = eff_div / med_dy
                fv = (0.5 * dy_fv + 0.5 * trend_3y) if trend_3y is not None else dy_fv
                return _finalize(
                    fv,
                    model_name="高股息雙錨估值（50% 修正殖利率 ＋ 50% 3 年趨勢線）",
                    basis_note=(
                        f"50% 殖利率法 [平滑年股利 ({eff_div:.2f}) ÷ 還原修正 3 年殖利率中位數 ({med_dy*100:.2f}%) = {dy_fv:.2f}] "
                        f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                        if trend_3y is not None
                        else f"平滑年股利 ({eff_div:.2f}) ÷ 還原修正 3 年殖利率中位數 ({med_dy*100:.2f}%)"
                    ),
                    multiple_used=med_dy * 100.0,
                    metric_used=eff_div,
                )
        fv = trend_3y or trend_5y
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（配息歷史不足降級）",
            basis_note="歷史配息資料不足，降級採用 3 年對數價格趨勢線中軸",
            is_fallback=True,
        )

    # 1. 穩健複利型
    if profile == "穩定複利型":
        if asset_type in ("ETF", "HIGH_DIV_ETF", "BOND_ETF"):
            fv = trend_5y
            return _finalize(
                fv,
                model_name="ETF 5 年對數趨勢線中軸",
                basis_note=f"ETF 採用過去 5 年對數價格線性回歸中軸 exp(a + b·t) = {fv:.2f}" if fv else "",
            )
        if eps_usable and multiples["pe"]:
            med_pe = float(np.median(multiples["pe"]))
            pe_fv = snap["ttm_eps"] * med_pe
            fv = (0.5 * pe_fv + 0.5 * trend_3y) if trend_3y is not None else pe_fv
            return _finalize(
                fv,
                model_name="穩定複利雙錨估值（50% 5 年 PE ＋ 50% 3 年趨勢線）",
                basis_note=(
                    f"50% 基本面 [TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE ({med_pe:.2f}x) = {pe_fv:.2f}] "
                    f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                    if trend_3y is not None
                    else f"TTM EPS ({snap['ttm_eps']:.2f}) × 過去 5 年 PE 中位數 ({med_pe:.2f}x)"
                ),
                multiple_used=med_pe,
                metric_used=snap["ttm_eps"],
            )
        # Fallback: PBR + Trendline -> Log Trendline
        if snap["bvps"] is not None and snap["bvps"] > 0 and multiples["pbr"]:
            med_pbr = float(np.median(multiples["pbr"]))
            pbr_fv = snap["bvps"] * med_pbr
            fv = (0.5 * pbr_fv + 0.5 * trend_3y) if trend_3y is not None else pbr_fv
            return _finalize(
                fv,
                model_name="5 年 PBR ＋ 趨勢線（PE 降級替代）",
                basis_note=f"TTM EPS <= 0 或缺歷史 PE，降級採 BVPS ({snap['bvps']:.2f}) × 5 年 PBR ({med_pbr:.2f}x) 與 3 年趨勢線折衷",
                multiple_used=med_pbr,
                metric_used=snap["bvps"],
                is_fallback=True,
            )
        fv = trend_3y or trend_5y
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（降級替代）",
            basis_note="缺少有效 TTM EPS / PE 歷史，降級採用 3 年對數價格線性回歸中軸",
            is_fallback=True,
        )

    # 2. 高爆發成長型 (Empirically validated 50% 5Y PE Median + 50% 5Y Log-Trendline blend;
    #    10-stock A/B backtest boosted avg 1Y hit rate from 21.9% (PEG=1.0) -> 59.9%!)
    if profile == "高爆發成長型":
        if asset_type in ("ETF", "HIGH_DIV_ETF", "BOND_ETF"):
            fv = _compute_log_trend_midpoint(closes_5y)
            return _finalize(
                fv,
                model_name="ETF 5 年對數趨勢線中軸（ETF 替代）",
                basis_note="ETF 無個股本益比，採過去 5 年對數價格線性回歸中軸",
                is_fallback=True,
            )
        trend_fv = _compute_log_trend_midpoint(closes_5y)
        pe_fv: Optional[float] = None
        pe_note_part = ""
        med_pe_used: Optional[float] = None
        if eps_usable and multiples["pe"]:
            med_pe_used = min(60.0, float(np.median(multiples["pe"])))
            pe_fv = snap["ttm_eps"] * med_pe_used
            pe_note_part = f"TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE 中位數 ({med_pe_used:.1f}x) = {pe_fv:.2f}"
        elif (
            allow_forward_estimates
            and forward_eps is not None
            and forward_eps > 0
            and multiples["pe"]
        ):
            med_pe_used = min(60.0, float(np.median(multiples["pe"])))
            pe_fv = forward_eps * med_pe_used
            pe_note_part = f"Forward EPS ({forward_eps:.2f}) × 5 年 PE 中位數 ({med_pe_used:.1f}x) = {pe_fv:.2f}"

        if pe_fv is not None and trend_fv is not None:
            fv = 0.5 * pe_fv + 0.5 * trend_fv
            return _finalize(
                fv,
                model_name="高爆發成長雙錨估值（50% 5 年 PE ＋ 50% 對數趨勢線）",
                basis_note=f"50% 基本面 [{pe_note_part}] ＋ 50% 5 年對數趨勢線中軸 ({trend_fv:.2f})",
                multiple_used=med_pe_used,
                metric_used=snap["ttm_eps"] or forward_eps,
            )
        if pe_fv is not None:
            return _finalize(
                pe_fv,
                model_name="5 年 PE 中位數（缺趨勢線降級）",
                basis_note=pe_note_part,
                multiple_used=med_pe_used,
                metric_used=snap["ttm_eps"] or forward_eps,
                is_fallback=True,
            )
        # Fallback when EPS <= 0: blend PSR + Trendline or pure Trendline
        if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
            med_psr = float(np.median(multiples["psr"]))
            psr_fv = snap["ttm_sps"] * med_psr
            fv = (0.5 * psr_fv + 0.5 * trend_fv) if trend_fv is not None else psr_fv
            return _finalize(
                fv,
                model_name="5 年 PSR ＋ 對數趨勢線（EPS<=0 降級）",
                basis_note=f"TTM EPS <= 0，切換至 TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR ({med_psr:.2f}x) 並與趨勢線折衷",
                multiple_used=med_psr,
                metric_used=snap["ttm_sps"],
                is_fallback=True,
            )
        return _finalize(
            trend_fv,
            model_name="5 年對數趨勢線中軸（降級替代）",
            basis_note="缺少有效 EPS 與 SPS 財報，降級採用 5 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 3. 題材脈衝型 (Capped PSR <= 15x + 30% 3Y trendline buffer to prevent bubble-fade overvaluation)
    if profile == "題材脈衝型":
        if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
            p75_psr = min(15.0, float(np.percentile(multiples["psr"], 75)))
            psr_fv = snap["ttm_sps"] * p75_psr
            fv = (0.7 * psr_fv + 0.3 * trend_3y) if trend_3y is not None else psr_fv
            return _finalize(
                fv,
                model_name="題材動能雙錨估值（70% 5 年 PSR 75分位上限 15x ＋ 30% 3 年趨勢線）",
                basis_note=(
                    f"70% 營收動能 [TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR 75% 分位 ({p75_psr:.2f}x，上限 15x) = {psr_fv:.2f}] "
                    f"＋ 30% 3 年對數趨勢線 ({trend_3y:.2f})"
                    if trend_3y is not None
                    else f"TTM 每股營收 ({snap['ttm_sps']:.2f}) × 過去 5 年 PSR 75% 分位 ({p75_psr:.2f}x，上限 15x)"
                ),
                multiple_used=p75_psr,
                metric_used=snap["ttm_sps"],
            )
        if snap["bvps"] is not None and snap["bvps"] > 0 and multiples["pbr"]:
            p75_pbr = float(np.percentile(multiples["pbr"], 75))
            fv = snap["bvps"] * p75_pbr
            return _finalize(
                fv,
                model_name="5 年 PBR 第 75 百分位（PSR 降級替代）",
                basis_note=f"缺少有效 SPS/PSR，降級採用 BVPS ({snap['bvps']:.2f}) × 5 年 PBR 75% 分位 ({p75_pbr:.2f}x)",
                multiple_used=p75_pbr,
                metric_used=snap["bvps"],
                is_fallback=True,
            )
        fv = _compute_log_trend_midpoint(closes_5y)
        return _finalize(
            fv,
            model_name="5 年對數趨勢線中軸（降級替代）",
            basis_note="缺少有效 SPS 與 BVPS 財報，降級採用 5 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 4. 防禦牛皮型 (50% 修正殖利率 ＋ 50% 3 年對數趨勢線)
    if profile == "防禦牛皮型":
        if asset_type == "BOND_ETF":
            fv = _compute_bond_regime_midpoint(closes_5y)
            return _finalize(
                fv,
                model_name="債券 ETF 利率適應雙錨估值",
                basis_note=f"債券型 ETF 採用 50% 1 年均線 ＋ 50% 2 年對數趨勢線中軸 ({fv:.2f})" if fv else "",
            )
        if eff_div > 0 and multiples["div_yield"]:
            med_dy = float(np.median(multiples["div_yield"]))
            if med_dy > 0.002:
                dy_fv = eff_div / med_dy
                fv = (0.5 * dy_fv + 0.5 * trend_3y) if trend_3y is not None else dy_fv
                return _finalize(
                    fv,
                    model_name="防禦牛皮雙錨估值（50% 修正殖利率 ＋ 50% 3 年趨勢線）",
                    basis_note=(
                        f"50% 殖利率法 [平滑年股利 ({eff_div:.2f}) ÷ 還原修正 3 年殖利率中位數 ({med_dy*100:.2f}%) = {dy_fv:.2f}] "
                        f"＋ 50% 3 年對數趨勢線 ({trend_3y:.2f})"
                        if trend_3y is not None
                        else f"平滑年股利 ({eff_div:.2f}) ÷ 3 年殖利率中位數 ({med_dy*100:.2f}%)"
                    ),
                    multiple_used=med_dy * 100.0,
                    metric_used=eff_div,
                )
        # Fallback if non-dividend-paying defensive asset
        if snap["ttm_eps"] is not None and snap["ttm_eps"] > 0 and multiples["pe"]:
            med_pe = float(np.median(multiples["pe"]))
            pe_fv = snap["ttm_eps"] * med_pe
            fv = (0.5 * pe_fv + 0.5 * trend_3y) if trend_3y is not None else pe_fv
            return _finalize(
                fv,
                model_name="5 年 PE ＋ 趨勢線（無配息降級替代）",
                basis_note=f"無現金配息紀錄，降級採用 TTM EPS ({snap['ttm_eps']:.2f}) × 5 年 PE ({med_pe:.2f}x) 與 3 年趨勢線折衷",
                multiple_used=med_pe,
                metric_used=snap["ttm_eps"],
                is_fallback=True,
            )
        fv = trend_3y or _compute_linear_ma_midpoint(closes_5y)
        return _finalize(
            fv,
            model_name="3 年對數趨勢線中軸（降級替代）",
            basis_note="無配息與 PE 歷史，降級採用過去 3 年對數趨勢線中軸",
            is_fallback=True,
        )

    # 5. 景氣循環型 (NEVER uses PE! De-sloped Dual-Anchor: 50% comparable-regime 5Y PBR capped 15x + 50% 3Y horizontal SMA)
    if profile == "景氣循環型":
        sma_3y = float(np.mean(closes_3y)) if len(closes_3y) >= 30 else None
        if snap["bvps"] is not None and snap["bvps"] > 0 and len(multiples["pbr"]) >= 4:
            med_pbr = min(15.0, float(np.median(multiples["pbr"])))
            pbr_fv = snap["bvps"] * med_pbr
            fv = (0.5 * pbr_fv + 0.5 * sma_3y) if sma_3y is not None else pbr_fv
            return _finalize(
                fv,
                model_name="景氣循環去斜率雙錨（50% 5 年 PBR ＋ 50% 3 年水平均線，禁用 PE）",
                basis_note=(
                    f"50% 淨值錨 [最新 BVPS ({snap['bvps']:.2f}) × 可比區間 5 年 PBR ({med_pbr:.2f}x) = {pbr_fv:.2f}] "
                    f"＋ 50% 3 年水平均線中軸 ({sma_3y:.2f}，去斜率防週期高點接刀)"
                    if sma_3y is not None
                    else f"最新每股淨值 BVPS ({snap['bvps']:.2f}) × 過去 5 年 PBR 中位數 ({med_pbr:.2f}x)"
                ),
                multiple_used=med_pbr,
                metric_used=snap["bvps"],
            )
        if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
            med_psr = float(np.median(multiples["psr"]))
            psr_fv = snap["ttm_sps"] * med_psr
            fv = (0.5 * psr_fv + 0.5 * sma_3y) if sma_3y is not None else psr_fv
            return _finalize(
                fv,
                model_name="5 年 PSR ＋ 3 年水平均線（PBR 降級，禁用 PE）",
                basis_note=f"缺少可比區間 PBR，降級採用 TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR ({med_psr:.2f}x) 與 3 年水平均線折衷",
                multiple_used=med_psr,
                metric_used=snap["ttm_sps"],
                is_fallback=True,
            )
        fv = sma_3y or _compute_linear_ma_midpoint(closes_5y)
        return _finalize(
            fv,
            model_name="3 年水平均線中軸（循環股降級，禁用 PE）",
            basis_note="缺少有效 BVPS / SPS，降級採用 3 年水平移動平均中軸",
            is_fallback=True,
        )

    # 6. 價值陷阱／結構性衰退型 (25% margin-of-safety penalty; skip PBR for asset-light stocks where BVPS/P < 15%)
    if (not is_asset_light_bvps) and snap["bvps"] is not None and snap["bvps"] > 0 and multiples["pbr"]:
        p25_pbr = float(np.percentile(multiples["pbr"], 25))
        fv = snap["bvps"] * p25_pbr * 0.75
        return _finalize(
            fv,
            model_name="衰退懲罰 PBR 估值（25% 分位 × 0.75 折價）",
            basis_note=f"最新 BVPS ({snap['bvps']:.2f}) × 5 年 PBR 25% 分位 ({p25_pbr:.2f}x) × 0.75 安全邊際懲罰",
            multiple_used=p25_pbr * 0.75,
            metric_used=snap["bvps"],
        )
    if snap["ttm_sps"] is not None and snap["ttm_sps"] > 0 and multiples["psr"]:
        p25_psr = float(np.percentile(multiples["psr"], 25))
        fv = snap["ttm_sps"] * p25_psr * 0.75
        return _finalize(
            fv,
            model_name="衰退懲罰 PSR 估值（× 0.75 折價）",
            basis_note=(
                f"{'輕資產股跳過 PBR，' if is_asset_light_bvps else '缺少有效 BVPS，'}"
                f"改採 TTM SPS ({snap['ttm_sps']:.2f}) × 5 年 PSR 25% 分位 ({p25_psr:.2f}x) × 0.75 安全邊際懲罰"
            ),
            multiple_used=p25_psr * 0.75,
            metric_used=snap["ttm_sps"],
            is_fallback=True,
        )
    trend_fv = _compute_log_trend_midpoint(closes_5y)
    fv = trend_fv * 0.75 if trend_fv is not None else None
    return _finalize(
        fv,
        model_name="衰退懲罰趨勢線中軸（× 0.75 折價）",
        basis_note="缺少有效 BVPS / SPS，降級採用 5 年對數趨勢線中軸並強制施加 25% 安全邊際折價",
        is_fallback=True,
    )


# ---------------------------------------------------------------------------
# SEC EDGAR & yfinance Real Data Fetching (with Local Disk Cache)
# ---------------------------------------------------------------------------


def _extract_sec_instant_series(
    facts: Dict[str, Any],
    tag_priority: Sequence[str],
    preferred_units: Sequence[str],
) -> Dict[date, Tuple[float, date]]:
    """Extract balance-sheet instant facts (e.g. StockholdersEquity, Shares) with actual `filed` dates."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    if not isinstance(us_gaap, dict):
        return {}

    resolved: Dict[date, Tuple[float, date]] = {}
    for tag in tag_priority:
        tag_obj = us_gaap.get(tag)
        if not isinstance(tag_obj, dict):
            continue
        units_dict = tag_obj.get("units", {})
        if not isinstance(units_dict, dict):
            continue
        raw_entries: List[Dict[str, Any]] = []
        for uk in preferred_units:
            if uk in units_dict and isinstance(units_dict[uk], list):
                raw_entries = units_dict[uk]
                break
        if not raw_entries:
            continue
        for entry in raw_entries:
            form = str(entry.get("form", "")).strip().upper()
            if form and form not in VALID_SEC_FORMS:
                continue
            end_dt = _to_date(entry.get("end"))
            filed_dt = _to_date(entry.get("filed"))
            val = _safe_float(entry.get("val"))
            if end_dt is None or filed_dt is None or val is None:
                continue
            prev = resolved.get(end_dt)
            if prev is None or filed_dt >= prev[1]:
                resolved[end_dt] = (val, filed_dt)
        if len(resolved) >= 8:
            break
    return resolved


def _build_sec_quarterly_records(
    symbol: str,
    cache_dir: Optional[Path] = None,
    split_events: Sequence[Tuple[str, float]] = (),
) -> List[QuarterlyFinancialRecord]:
    """Build full multi-year Point-in-Time quarterly records from SEC EDGAR XBRL Company Facts.

    Each per-share / share-count fact is split-adjusted using its OWN exact SEC `filed` date
    against `split_events` (facts filed before a split are pre-split; facts restated in a
    later 10-K/10-Q after a split are already post-split).
    """
    facts = _fetch_sec_company_facts(symbol, cache_dir=cache_dir)
    if not facts:
        return []

    today = date.today()
    eps_series = extract_sec_quarterly_series(
        facts,
        DILUTED_EPS_XBRL_TAGS,
        today,
        ("USD/shares",),
        split_events=split_events,
    )
    rev_series = extract_sec_quarterly_series(facts, REVENUE_XBRL_TAGS, today, ("USD",))
    eq_map = _extract_sec_instant_series(facts, EQUITY_XBRL_TAGS, ("USD",))
    sh_map = _extract_sec_instant_series(facts, SHARES_XBRL_TAGS, ("shares",))

    eps_map = {d: (v, f) for d, v, f in eps_series}
    rev_map = {d: (v, f) for d, v, f in rev_series}

    all_dates = sorted(set(eps_map.keys()) | set(rev_map.keys()) | set(eq_map.keys()))
    if not all_dates:
        return []

    def _split_factor_for_filed(filed_dt: date) -> float:
        factor = 1.0
        f_iso = filed_dt.isoformat()
        for sp_date, sp_ratio in split_events:
            if f_iso < sp_date and sp_ratio > 0:
                factor *= sp_ratio
        return factor

    def _nearest(mapping: Dict[date, Tuple[float, date]], target: date, tol_days: int = 15) -> Optional[Tuple[float, date]]:
        if target in mapping:
            return mapping[target]
        best_k = None
        best_gap = tol_days + 1
        for k in mapping.keys():
            gap = abs((k - target).days)
            if gap <= tol_days and gap < best_gap:
                best_gap = gap
                best_k = k
        return mapping[best_k] if best_k is not None else None

    records: List[QuarterlyFinancialRecord] = []
    for d in all_dates:
        eps_pair = _nearest(eps_map, d)
        rev_pair = _nearest(rev_map, d)
        eq_pair = _nearest(eq_map, d)
        sh_pair = _nearest(sh_map, d)

        filed_candidates = [p[1] for p in (eps_pair, rev_pair, eq_pair, sh_pair) if p is not None]
        if not filed_candidates:
            continue
        # Use earliest filing date among components; if SEC comparative restatement stamped a
        # multi-year-later 10-K date (> 180d after quarter end), use conservative period_end + 45d
        # so the historical quarter remains visible at its original public release window.
        raw_filed = min(filed_candidates)
        if (raw_filed - d).days > 180:
            filing_dt = d + timedelta(days=DEFAULT_FILING_LAG_DAYS)
        else:
            filing_dt = raw_filed

        eps_val: Optional[float] = eps_pair[0] if eps_pair is not None else None

        rev_val = rev_pair[0] if rev_pair else None
        eq_val = eq_pair[0] if eq_pair else None
        sh_val: Optional[float] = None
        if sh_pair is not None and sh_pair[0] > 0:
            sh_sf = _split_factor_for_filed(sh_pair[1])
            sh_val = sh_pair[0] * sh_sf

        sps_val = (rev_val / sh_val) if (rev_val is not None and sh_val is not None and sh_val > 0) else None
        bvps_val = (eq_val / sh_val) if (eq_val is not None and sh_val is not None and sh_val > 0) else None

        records.append(
            QuarterlyFinancialRecord(
                period_end=d.isoformat(),
                filing_date=filing_dt.isoformat(),
                eps=eps_val,
                revenue=rev_val,
                shares=sh_val,
                sps=sps_val,
                equity=eq_val,
                bvps=bvps_val,
            )
        )
    return records


def _extract_yf_quarterly_records(ticker_obj: yf.Ticker) -> List[QuarterlyFinancialRecord]:
    """Extract quarterly EPS, Revenue, Equity, Shares from yfinance with conservative +45d filing lag."""
    records_by_pe: Dict[str, QuarterlyFinancialRecord] = {}

    def _find_row(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[pd.Series]:
        if df is None or df.empty:
            return None
        idx_map = {str(i).strip().lower(): i for i in df.index}
        for c in candidates:
            if c.lower() in idx_map:
                return df.loc[idx_map[c.lower()]]
        return None

    try:
        inc = ticker_obj.quarterly_income_stmt
    except Exception:
        inc = pd.DataFrame()
    try:
        bs = ticker_obj.quarterly_balance_sheet
    except Exception:
        bs = pd.DataFrame()

    eps_row = _find_row(inc, ("Diluted EPS", "Basic EPS"))
    rev_row = _find_row(inc, ("Total Revenue", "Operating Revenue", "Revenue"))
    sh_inc_row = _find_row(inc, ("Diluted Average Shares", "Basic Average Shares"))
    eq_row = _find_row(
        bs,
        (
            "Stockholders Equity",
            "Common Stock Equity",
            "Total Equity Gross Minority Interest",
        ),
    )
    sh_bs_row = _find_row(bs, ("Ordinary Shares Number", "Share Issued"))

    all_cols: List[date] = []
    for df in (inc, bs):
        if isinstance(df, pd.DataFrame) and not df.empty:
            for col in df.columns:
                dt = _to_date(col)
                if dt is not None:
                    all_cols.append(dt)

    for pe_dt in sorted(set(all_cols)):
        pe_str = pe_dt.isoformat()
        filing_str = (pe_dt + timedelta(days=DEFAULT_FILING_LAG_DAYS)).isoformat()

        def _get_val(series: Optional[pd.Series]) -> Optional[float]:
            if series is None:
                return None
            for k, v in series.items():
                kd = _to_date(k)
                if kd is not None and abs((kd - pe_dt).days) <= 10:
                    return _safe_float(v)
            return None

        eps_val = _get_val(eps_row)
        rev_val = _get_val(rev_row)
        eq_val = _get_val(eq_row)
        sh_val = _get_val(sh_bs_row) or _get_val(sh_inc_row)
        if sh_val is not None and sh_val <= 0:
            sh_val = None

        sps_val = (rev_val / sh_val) if (rev_val is not None and sh_val is not None) else None
        bvps_val = (eq_val / sh_val) if (eq_val is not None and sh_val is not None) else None

        if any(v is not None for v in (eps_val, rev_val, bvps_val)):
            records_by_pe[pe_str] = QuarterlyFinancialRecord(
                period_end=pe_str,
                filing_date=filing_str,
                eps=eps_val,
                revenue=rev_val,
                shares=sh_val,
                sps=sps_val,
                equity=eq_val,
                bvps=bvps_val,
            )

    return [records_by_pe[k] for k in sorted(records_by_pe.keys())]


def _ranking_cache_path(symbol: str, market: MarketType, cache_dir: Optional[Path] = None) -> Path:
    base = (cache_dir or settings.CACHE_DIR) / "stock_ranking"
    base.mkdir(parents=True, exist_ok=True)
    safe = symbol.strip().upper().replace("/", "_").replace("\\", "_")
    return base / f"{market}_{safe}.json"


def _detect_asset_type(
    symbol: str,
    quote_type: str,
    sector: str,
    trailing_dy: Optional[float],
    name: str = "",
) -> Literal["EQUITY", "ETF", "BOND_ETF", "HIGH_DIV_ETF", "LEVERAGED_ETF"]:
    sym_u = symbol.strip().upper()
    name_l = (name or "").lower()
    is_etf_like = quote_type.upper() == "ETF" or "ETF" in sector.upper()
    if sym_u in LEVERAGED_STRATEGY_ETF_TICKERS or (
        is_etf_like and any(kw in name_l for kw in LEVERAGED_ETF_NAME_KEYWORDS)
    ):
        return "LEVERAGED_ETF"
    if sym_u in BOND_ETF_TICKERS or "債" in sector:
        return "BOND_ETF"
    if sym_u in HIGH_DIV_ETF_TICKERS or "高息" in sector or "高股息" in sector:
        return "HIGH_DIV_ETF"
    if is_etf_like:
        if trailing_dy is not None and trailing_dy >= 0.045:
            return "HIGH_DIV_ETF"
        return "ETF"
    return "EQUITY"


def fetch_ticker_fundamentals_bundle(
    symbol: str,
    market: MarketType,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Optional[TickerFundamentalsBundle]:
    """Fetch full max-history adjusted OHLCV + dividends + metadata + PIT financials."""
    std_sym = symbol.strip().upper()
    if market == "TW" and not (std_sym.endswith(".TW") or std_sym.endswith(".TWO")):
        std_sym = f"{std_sym}.TW"

    cpath = _ranking_cache_path(std_sym, market, cache_dir=cache_dir)
    if use_cache and cpath.exists():
        age_hours = (time.time() - cpath.stat().st_mtime) / 3600.0
        if age_hours <= RANKING_CACHE_TTL_HOURS:
            try:
                return TickerFundamentalsBundle.model_validate_json(cpath.read_text(encoding="utf-8"))
            except Exception:
                pass

    ticker_obj = yf.Ticker(std_sym)
    try:
        df = ticker_obj.history(period="max", auto_adjust=True, actions=True)
    except Exception as exc:
        logger.warning("Failed yfinance max history for %s: %s", std_sym, exc)
        df = pd.DataFrame()

    if df.empty and market == "TW" and std_sym.endswith(".TW"):
        alt_sym = std_sym[:-3] + ".TWO"
        try:
            ticker_obj = yf.Ticker(alt_sym)
            df = ticker_obj.history(period="max", auto_adjust=True, actions=True)
            if not df.empty:
                std_sym = alt_sym
        except Exception:
            df = pd.DataFrame()

    if df is None or df.empty or "Close" not in df.columns:
        return None

    df = df.copy()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    if len(df) < 30:
        return None

    df["_date_str"] = pd.to_datetime(df.index).strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["_date_str"], keep="last").sort_values("_date_str")

    div_col = df["Dividends"] if "Dividends" in df.columns else pd.Series(0.0, index=df.index)
    vol_col = df["Volume"] if "Volume" in df.columns else pd.Series(0, index=df.index)
    split_col = df["Stock Splits"] if "Stock Splits" in df.columns else pd.Series(0.0, index=df.index)

    split_events: List[Tuple[str, float]] = []
    for dt_str, sp_val in zip(df["_date_str"], split_col):
        if pd.notna(sp_val) and float(sp_val) > 0 and float(sp_val) != 1.0:
            split_events.append((str(dt_str), float(sp_val)))

    bars: List[DailyBar] = []
    for (_, row), d_val, v_val in zip(df.iterrows(), div_col, vol_col):
        c_val = float(row["Close"])
        o_val = float(row["Open"]) if pd.notna(row.get("Open")) and float(row["Open"]) > 0 else c_val
        h_val = float(row["High"]) if pd.notna(row.get("High")) and float(row["High"]) > 0 else c_val
        l_val = float(row["Low"]) if pd.notna(row.get("Low")) and float(row["Low"]) > 0 else c_val
        h_val = max(h_val, o_val, c_val)
        l_val = min(l_val, o_val, c_val)
        bars.append(
            DailyBar(
                date=str(row["_date_str"]),
                open=o_val,
                high=h_val,
                low=l_val,
                close=c_val,
                volume=int(v_val) if pd.notna(v_val) and float(v_val) >= 0 else 0,
                dividend=float(d_val) if pd.notna(d_val) and float(d_val) > 0 else 0.0,
            )
        )

    info: Dict[str, Any] = {}
    try:
        info = ticker_obj.info or {}
    except Exception:
        info = {}

    quote_type = str(info.get("quoteType") or "EQUITY").upper()
    name = str(info.get("shortName") or info.get("longName") or std_sym).strip()
    if market == "TW":
        try:
            from services.fx_fetcher import _load_or_fetch_tw_chinese_name_map

            raw_code = std_sym.split(".")[0]
            zh_name = _load_or_fetch_tw_chinese_name_map().get(raw_code)
            if zh_name:
                name = zh_name
        except Exception:
            pass

    sector = resolve_ticker_sector(std_sym, market, allow_network=False)
    if sector in ("其他", "其他產業", "Unknown", ""):
        yf_sec = str(info.get("sector") or info.get("category") or "").strip()
        if yf_sec:
            sector = yf_sec
        elif quote_type == "ETF":
            sector = "ETF"

    summary = str(info.get("longBusinessSummary") or "").strip()
    if not summary:
        if quote_type == "ETF":
            summary = f"{name}（{std_sym}）為 {market} 市場掛牌之指數股票型基金（ETF），類別：{sector}。"
        else:
            summary = f"{name}（{std_sym}）為 {market} 市場上市公司，所屬產業類別：{sector}。"

    forward_eps = _safe_float(info.get("forwardEps"))
    eg_raw = _safe_float(info.get("earningsGrowth"))
    rg_raw = _safe_float(info.get("revenueGrowth"))
    fwd_growth_pct: Optional[float] = None
    if eg_raw is not None and eg_raw > 0:
        fwd_growth_pct = eg_raw * 100.0
    elif rg_raw is not None and rg_raw > 0:
        fwd_growth_pct = rg_raw * 100.0

    # Trailing 12M dividend yield from actual bars
    ttm_div = sum(b.dividend for b in bars[-min(len(bars), TRADING_DAYS_PER_YEAR) :])
    trailing_dy = (ttm_div / bars[-1].close) if (ttm_div > 0 and bars[-1].close > 0) else None
    asset_type = _detect_asset_type(std_sym, quote_type, sector, trailing_dy, name=name)

    # Fetch PIT quarterly financials (only for equities; ETFs don't have corporate statements)
    quarterly_records: List[QuarterlyFinancialRecord] = []
    if asset_type == "EQUITY":
        if market == "US":
            quarterly_records = _build_sec_quarterly_records(
                std_sym, cache_dir=cache_dir, split_events=split_events
            )
        if len(quarterly_records) < 4:
            yf_recs = _extract_yf_quarterly_records(ticker_obj)
            if yf_recs:
                existing_pes = {r.period_end for r in quarterly_records}
                for r in yf_recs:
                    if r.period_end not in existing_pes:
                        quarterly_records.append(r)
                quarterly_records.sort(key=lambda x: x.period_end)

    bundle = TickerFundamentalsBundle(
        symbol=std_sym,
        name=name,
        market=market,
        sector=sector,
        asset_type=asset_type,
        business_summary=summary,
        forward_eps=forward_eps,
        forward_eps_growth_pct=fwd_growth_pct,
        trailing_dividend_yield=trailing_dy,
        bars=bars,
        quarterly_records=quarterly_records,
        fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    try:
        cpath.write_text(bundle.model_dump_json(), encoding="utf-8")
    except Exception:
        pass

    return bundle


# ---------------------------------------------------------------------------
# Full Metric + Classification + Valuation Pipeline for One Ticker
# ---------------------------------------------------------------------------


def _repair_tw_split_discontinuities(bars: Sequence[DailyBar]) -> List[DailyBar]:
    """Repair unadjusted Yahoo Finance overnight split/capital-reduction cliffs in TW history.

    TWSE/TPEx enforces a statutory daily price limit (±10%, ±7% pre-2015). Any overnight
    price discontinuity exceeding ±35% (e.g. 0050.TW's 2013-12-31 -> 2014-01-02 -75.1%
    missing 4-for-1 split adjustment in yfinance) is strictly a data-provider adjustment
    cliff, not a real market crash. Backward-stitching earlier bars by `open_t / close_{t-1}`
    preserves all genuine intraday/daily returns while eliminating fake cliffs.
    """
    if len(bars) < 2:
        return list(bars)

    arr = [b.model_copy() for b in bars]
    for i in range(len(arr) - 1, 0, -1):
        prev_c = arr[i - 1].close
        curr_c = arr[i].close
        curr_o = arr[i].open if arr[i].open > 0 else curr_c
        if prev_c <= 0 or curr_c <= 0:
            continue
        overnight_ret = curr_o / prev_c - 1.0
        close_ret = curr_c / prev_c - 1.0
        if abs(overnight_ret) > 0.35 or abs(close_ret) > 0.35:
            scale = curr_o / prev_c
            if 0.05 <= scale <= 20.0:
                for j in range(i):
                    arr[j].open *= scale
                    arr[j].high *= scale
                    arr[j].low *= scale
                    arr[j].close *= scale
                    arr[j].dividend *= scale
    return arr


_BENCH_VOL_CACHE: Dict[str, Optional[float]] = {}


def _get_benchmark_vol_1y(market: MarketType) -> Optional[float]:
    """Read cached 1-year annualized volatility of SPY / 0050.TW for bear-market vol denoising."""
    if market in _BENCH_VOL_CACHE:
        return _BENCH_VOL_CACHE[market]
    bench_sym = "SPY" if market == "US" else "0050.TW"
    cpath = _ranking_cache_path(bench_sym, market)
    val: Optional[float] = None
    if cpath.exists():
        try:
            b = TickerFundamentalsBundle.model_validate_json(cpath.read_text(encoding="utf-8"))
            b_bars = _repair_tw_split_discontinuities(b.bars) if market == "TW" else b.bars
            if len(b_bars) >= 60:
                c_1y = np.array([x.close for x in b_bars[-min(len(b_bars), TRADING_DAYS_PER_YEAR + 1) :]], dtype=np.float64)
                val, _, _ = compute_sharpe_sortino_vol(c_1y, market)
        except Exception:
            val = None
    _BENCH_VOL_CACHE[market] = val
    return val


def evaluate_ticker_ranking_row(bundle: TickerFundamentalsBundle) -> StockRankingRow:
    """Compute all 15 metrics, 7-tier classification, and dynamic live fair value."""
    bars = _repair_tw_split_discontinuities(bundle.bars) if bundle.market == "TW" else bundle.bars
    closes = np.array([b.close for b in bars], dtype=np.float64)
    n = len(closes)

    inception_date: Optional[str] = bars[0].date if bars else None
    inception_days: Optional[int] = None
    inception_years: Optional[float] = None
    inception_display = "—"
    if bars and len(bars) >= 2:
        d0 = date.fromisoformat(bars[0].date)
        d1 = date.fromisoformat(bars[-1].date)
        inception_days = max(1, (d1 - d0).days)
        inception_years = inception_days / 365.25
        inception_display = f"{bars[0].date} ({inception_years:.1f}年)"

    # All-time CAGR
    cagr_all: Optional[float] = None
    if inception_years is not None and inception_years >= 0.25 and closes[0] > 0 and closes[-1] > 0:
        ratio = closes[-1] / closes[0]
        if ratio > 0:
            cagr_all = float(ratio ** (1.0 / inception_years) - 1.0)

    # 1-Year Return (past 252 trading days)
    closes_1y = closes[-min(n, TRADING_DAYS_PER_YEAR + 1) :]
    return_1y: Optional[float] = None
    if len(closes_1y) >= 200 and closes_1y[0] > 0:
        return_1y = float(closes_1y[-1] / closes_1y[0] - 1.0)

    mdd_all = compute_max_drawdown(closes)
    mdd_1y = compute_max_drawdown(closes_1y) if len(closes_1y) >= 60 else None
    vol_1y, sharpe_1y, sortino_1y = compute_sharpe_sortino_vol(closes_1y, bundle.market)

    t_obs_all = compute_hac_t_obs(closes)
    trend_r2_all, _, _ = compute_log_price_trend_r2(closes)
    t_obs_1y = compute_hac_t_obs(closes_1y) if len(closes_1y) >= 60 else None
    trend_r2_1y, _, _ = compute_log_price_trend_r2(closes_1y) if len(closes_1y) >= 60 else (None, None, None)

    # Use up to 10-year window (2,520 trading days) for growth-profile classification so 20-year-old
    # legacy history doesn't distort modern business profiles (leaderboard keeps full all-time stats).
    cls_bars = bars[-min(n, 10 * TRADING_DAYS_PER_YEAR) :]
    closes_cls = closes[-min(n, 10 * TRADING_DAYS_PER_YEAR) :]
    cagr_cls = cagr_all
    if len(cls_bars) >= 2 and closes_cls[0] > 0 and closes_cls[-1] > 0:
        d0_c = date.fromisoformat(cls_bars[0].date)
        d1_c = date.fromisoformat(cls_bars[-1].date)
        yrs_c = max(0.25, (d1_c - d0_c).days / 365.25)
        cagr_cls = float((closes_cls[-1] / closes_cls[0]) ** (1.0 / yrs_c) - 1.0)
    t_obs_cls = compute_hac_t_obs(closes_cls)
    trend_r2_cls, _, _ = compute_log_price_trend_r2(closes_cls)

    avg_3y_dy = _compute_avg_3y_div_yield(bars)
    bench_vol_1y = _get_benchmark_vol_1y(bundle.market)
    cls_res = classify_growth_profile(
        sector=bundle.sector,
        t_obs_all=t_obs_cls,
        trend_r2_all=trend_r2_cls,
        t_obs_1y=t_obs_1y,
        trend_r2_1y=trend_r2_1y,
        volatility_1y=vol_1y,
        sortino_1y=sortino_1y,
        closes_all=closes_cls,
        asset_type=bundle.asset_type,
        trailing_dividend_yield=bundle.trailing_dividend_yield,
        symbol=bundle.symbol,
        market=bundle.market,
        avg_3y_div_yield=avg_3y_dy,
        cagr_all=cagr_cls,
        mdd_1y=mdd_1y,
        history_bars_count=n,
        bench_vol_1y=bench_vol_1y,
    )

    as_of = bars[-1].date if bars else date.today().isoformat()
    val_res = compute_dynamic_fair_value(
        profile=cls_res.profile,
        asset_type=bundle.asset_type,
        bars_up_to_t=bars,
        records=bundle.quarterly_records,
        as_of_date=as_of,
        forward_eps=bundle.forward_eps,
        forward_eps_growth_pct=bundle.forward_eps_growth_pct,
        allow_forward_estimates=True,
    )

    return StockRankingRow(
        symbol=bundle.symbol,
        name=bundle.name,
        market=bundle.market,
        sector=bundle.sector,
        asset_type=bundle.asset_type,
        business_summary=bundle.business_summary,
        inception_date=inception_date,
        inception_days=inception_days,
        inception_years=inception_years,
        inception_display=inception_display,
        cagr_all=cagr_all,
        return_1y=return_1y,
        mdd_all=mdd_all,
        mdd_1y=mdd_1y,
        volatility_1y=vol_1y,
        sharpe_1y=sharpe_1y,
        sortino_1y=sortino_1y,
        t_obs_all=t_obs_all,
        trend_r2_all=trend_r2_all,
        t_obs_1y=t_obs_1y,
        trend_r2_1y=trend_r2_1y,
        growth_profile=cls_res.profile,
        growth_profile_display=cls_res.display_label,
        is_hybrid=cls_res.is_hybrid,
        is_low_fit=cls_res.is_low_fit,
        is_short_history=(n < 750),
        min_centroid_distance=cls_res.min_centroid_distance,
        is_high_dividend=cls_res.is_high_dividend,
        profile_reason=cls_res.reason,
        current_price=val_res.current_price,
        fair_value=val_res.fair_value,
        undervalued_price=val_res.undervalued_price,
        overvalued_price=val_res.overvalued_price,
        margin_band_pct=val_res.margin_band_pct,
        premium_discount_pct=val_res.premium_discount_pct,
        valuation_model_name=val_res.model_name,
        valuation_basis_note=val_res.basis_note,
    )


def sort_ranking_rows(
    rows: Sequence[StockRankingRow],
    sort_by: Optional[str],
    direction: Literal["default", "asc", "desc"] = "default",
) -> List[StockRankingRow]:
    """3-state sort (asc / desc / default) guaranteeing null / NaN values ALWAYS sit at the bottom."""
    row_list = list(rows)
    if not sort_by or direction == "default":
        return row_list

    field_name = "inception_days" if sort_by == "inception_date" else sort_by
    valid_items: List[Tuple[float, StockRankingRow]] = []
    null_items: List[StockRankingRow] = []

    for row in row_list:
        raw = getattr(row, field_name, None)
        val = _safe_float(raw)
        if val is None:
            null_items.append(row)
        else:
            valid_items.append((val, row))

    reverse = direction == "desc"
    valid_items.sort(key=lambda item: item[0], reverse=reverse)
    return [item[1] for item in valid_items] + null_items


# ---------------------------------------------------------------------------
# Full Top-100 US + Top-100 TW + Core ETFs Universe & Snapshot Builder
# ---------------------------------------------------------------------------

CORE_ETF_UNIVERSE: List[Tuple[str, MarketType]] = [
    ("SPY", "US"),
    ("QQQ", "US"),
    ("SCHD", "US"),
    ("TLT", "US"),
    ("SGOV", "US"),
    ("0050.TW", "TW"),
    ("0056.TW", "TW"),
    ("00878.TW", "TW"),
    ("00919.TW", "TW"),
    ("00864B.TWO", "TW"),
]

RANKING_SNAPSHOT_PATH: Path = settings.REPORTS_DIR / "stock_ranking_latest.json"


def load_full_ranking_universe() -> List[Tuple[str, MarketType]]:
    """Load US Top-100 + TW Top-100 + Core ETFs (~210 tickers) deduplicated in order."""
    from config import BASE_DIR

    universe: List[Tuple[str, MarketType]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(sym: str, mkt: MarketType) -> None:
        s = sym.strip().upper()
        if not s or s.startswith("#"):
            return
        if mkt == "TW" and not (s.endswith(".TW") or s.endswith(".TWO")):
            s = f"{s}.TW"
        key = (mkt, s)
        if key not in seen:
            seen.add(key)
            universe.append((s, mkt))

    for sym, mkt in CORE_ETF_UNIVERSE:
        _add(sym, mkt)

    us_path = BASE_DIR / "configs" / "us_top100_watchlist.txt"
    if us_path.exists():
        for line in us_path.read_text(encoding="utf-8").splitlines():
            _add(line, "US")

    tw_path = BASE_DIR / "configs" / "tw_top100_watchlist.txt"
    if tw_path.exists():
        for line in tw_path.read_text(encoding="utf-8").splitlines():
            _add(line, "TW")

    return universe


def build_ranking_snapshot(
    universe: Optional[Sequence[Tuple[str, MarketType]]] = None,
    max_workers: int = 8,
    output_path: Path = RANKING_SNAPSHOT_PATH,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Concurrently fetch real data & evaluate all ~210 tickers, saving lightweight JSON snapshot."""
    target = list(universe) if universe is not None else load_full_ranking_universe()
    results_map: Dict[Tuple[str, MarketType], StockRankingRow] = {}
    failed: List[str] = []

    def _worker(item: Tuple[str, MarketType]) -> Tuple[Tuple[str, MarketType], Optional[StockRankingRow]]:
        sym, mkt = item
        try:
            bundle = fetch_ticker_fundamentals_bundle(sym, mkt, use_cache=use_cache)
            if bundle is None:
                return item, None
            row = evaluate_ticker_ranking_row(bundle)
            return item, row
        except Exception as exc:
            logger.warning("Ranking snapshot skipped %s (%s): %s", sym, mkt, exc)
            return item, None

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_worker, item) for item in target]
        done_count = 0
        for fut in as_completed(futures):
            item, row = fut.result()
            done_count += 1
            if row is not None:
                results_map[item] = row
            else:
                failed.append(f"{item[1]}:{item[0]}")
            if done_count % 25 == 0 or done_count == len(target):
                print(f"[Ranking Snapshot] Progress: {done_count}/{len(target)} (ok={len(results_map)}, failed={len(failed)})", flush=True)

    ordered_rows = [results_map[item].model_dump(mode="json") for item in target if item in results_map]
    taipei_tz = timezone(timedelta(hours=8))
    payload = {
        "generated_at": datetime.now(taipei_tz).strftime("%Y-%m-%d %H:%M:%S"),
        "total_requested": len(target),
        "total_loaded": len(ordered_rows),
        "failed_tickers": failed,
        "rows": ordered_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_ranking_snapshot(snapshot_path: Path = RANKING_SNAPSHOT_PATH) -> Tuple[List[StockRankingRow], str]:
    """Load precomputed real-data ranking snapshot (< 0.1s) and return (rows, generated_at)."""
    if not snapshot_path.exists():
        return [], ""
    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
        gen_at = str(raw.get("generated_at", "")).strip()
        rows = [StockRankingRow.model_validate(r) for r in raw.get("rows", [])]
        return rows, gen_at
    except Exception as exc:
        logger.warning("Failed to load ranking snapshot %s: %s", snapshot_path, exc)
        return [], ""


if __name__ == "__main__":
    summary = build_ranking_snapshot(max_workers=8, use_cache=True)
    print(
        f"Snapshot saved to {RANKING_SNAPSHOT_PATH}: "
        f"{summary['total_loaded']}/{summary['total_requested']} tickers at {summary['generated_at']}"
    )
