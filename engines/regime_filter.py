"""Layer 3: Market Regime Filter & Volatility-Targeted Position Sizing Engine.

Strictly point-in-time (zero look-ahead): classifies the benchmark index (SPY for US,
0050.TW for TW) into BULL, SIDEWAYS, or BEAR using only data on or before T0, and
allocates volatility-scaled weights inspired by Moskowitz, Ooi & Pedersen (2012) and
Moreira & Muir (2017).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from models.schemas import MarketType, PricePoint, QuantCheckResult, RegimeType
from services.rf_rate_provider import (
    DEFAULT_FALLBACK_RF_TW,
    DEFAULT_FALLBACK_RF_US,
    get_pit_risk_free_rate,
)

DEFAULT_BENCHMARK_BY_MARKET: Dict[MarketType, str] = {
    "US": "SPY",
    "TW": "0050.TW",
}


class RegimeConfig(BaseModel):
    """Configurable thresholds for benchmark-based market regime classification."""

    ma_window: int = Field(default=200, ge=50)
    momentum_window: int = Field(default=252, ge=60)
    vol_window: int = Field(default=20, ge=10)
    high_vol_threshold_us: float = Field(default=0.25, gt=0.0)
    high_vol_threshold_tw: float = Field(default=0.28, gt=0.0)
    use_dynamic_rf: bool = Field(default=True)
    risk_free_rate_us: float = Field(default=DEFAULT_FALLBACK_RF_US)
    risk_free_rate_tw: float = Field(default=DEFAULT_FALLBACK_RF_TW)
    bull_risk_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    sideways_risk_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)
    bear_risk_multiplier: float = Field(default=0.0, ge=0.0, le=1.0)


class MarketRegimeState(BaseModel):
    """Point-in-time market regime classification and risk budget multiplier."""

    as_of_date: str
    market: MarketType
    benchmark_ticker: str
    regime: RegimeType
    risk_multiplier: float = Field(..., ge=0.0, le=1.0)
    close_vs_ma200_pct: float
    excess_mom_12m: float
    vol_20d_ann: float
    explanation: str


def classify_market_regime(
    benchmark_prices: Sequence[PricePoint],
    market: MarketType,
    benchmark_ticker: Optional[str] = None,
    as_of_date: Optional[str] = None,
    config: Optional[RegimeConfig] = None,
) -> MarketRegimeState:
    """Classify market regime strictly using benchmark prices <= as_of_date (zero look-ahead)."""
    cfg = config or RegimeConfig()
    bm_ticker = benchmark_ticker or DEFAULT_BENCHMARK_BY_MARKET[market]

    sorted_pts = sorted(benchmark_prices, key=lambda p: p.date)
    if as_of_date is not None:
        sorted_pts = [p for p in sorted_pts if p.date <= as_of_date]

    if len(sorted_pts) < 60:
        last_date = sorted_pts[-1].date if sorted_pts else (as_of_date or "N/A")
        return MarketRegimeState(
            as_of_date=last_date,
            market=market,
            benchmark_ticker=bm_ticker,
            regime="SIDEWAYS",
            risk_multiplier=cfg.sideways_risk_multiplier,
            close_vs_ma200_pct=0.0,
            excess_mom_12m=0.0,
            vol_20d_ann=0.0,
            explanation="基準指數歷史資料不足 60 個交易日，保守採用 SIDEWAYS 體制（風險預算 50%）。",
        )

    closes = np.asarray([p.close for p in sorted_pts], dtype=np.float64)
    last_date = sorted_pts[-1].date
    last_close = float(closes[-1])

    # 1. Trend vs MA200 (or available window if < 200)
    ma_len = min(cfg.ma_window, len(closes))
    ma200 = float(np.mean(closes[-ma_len:]))
    close_vs_ma200_pct = float((last_close - ma200) / ma200) if ma200 > 0.0 else 0.0

    # 2. 12-month excess log momentum (or available window)
    if cfg.use_dynamic_rf:
        rf = get_pit_risk_free_rate(
            as_of_date=last_date,
            market=market,
            fallback_tw=cfg.risk_free_rate_tw,
            fallback_us=cfg.risk_free_rate_us,
        )
    else:
        rf = cfg.risk_free_rate_tw if market == "TW" else cfg.risk_free_rate_us
    mom_len = min(cfg.momentum_window, len(closes) - 1)
    raw_mom = float(np.log(last_close / closes[-1 - mom_len]))
    excess_mom_12m = raw_mom - rf * (mom_len / 252.0)

    # 3. Realized 20-day annualized volatility
    log_rets = np.log(closes[1:] / closes[:-1])
    vol_tail = log_rets[-min(cfg.vol_window, len(log_rets)) :]
    vol_20d_ann = float(np.std(vol_tail, ddof=1) * np.sqrt(252.0)) if len(vol_tail) >= 2 else 0.0
    high_vol_limit = cfg.high_vol_threshold_tw if market == "TW" else cfg.high_vol_threshold_us

    # Regime classification rules (economic & trend-following first principles)
    if close_vs_ma200_pct < 0.0 and excess_mom_12m <= 0.0:
        regime: RegimeType = "BEAR"
        risk_mult = cfg.bear_risk_multiplier
        explanation = (
            f"空頭防禦體制 (BEAR)：{bm_ticker} 收盤低於 {ma_len} 日均線 ({close_vs_ma200_pct:+.1%}) "
            f"且 12M 超額動能轉負 ({excess_mom_12m:+.1%})，啟動左尾保護，目標風險預算縮減至 {risk_mult:.0%}。"
        )
    elif close_vs_ma200_pct > 0.0 and excess_mom_12m > 0.0 and vol_20d_ann <= high_vol_limit:
        regime = "BULL"
        risk_mult = cfg.bull_risk_multiplier
        explanation = (
            f"多頭趨勢體制 (BULL)：{bm_ticker} 站上 {ma_len} 日均線 ({close_vs_ma200_pct:+.1%})、"
            f"12M 超額動能為正 ({excess_mom_12m:+.1%}) 且 20 日年化波動率受控 ({vol_20d_ann:.1%} <= {high_vol_limit:.0%})，"
            f"允許滿額風險預算 ({risk_mult:.0%})。"
        )
    else:
        regime = "SIDEWAYS"
        risk_mult = cfg.sideways_risk_multiplier
        vol_note = (
            f"近期波動率偏高 ({vol_20d_ann:.1%} > {high_vol_limit:.0%})"
            if vol_20d_ann > high_vol_limit
            else f"均線位置 ({close_vs_ma200_pct:+.1%}) 與 12M 動能 ({excess_mom_12m:+.1%}) 出現分歧"
        )
        explanation = (
            f"盤整警戒體制 (SIDEWAYS)：{bm_ticker} {vol_note}，風險預算降至 {risk_mult:.0%} 以防範震盪雙巴。"
        )

    return MarketRegimeState(
        as_of_date=last_date,
        market=market,
        benchmark_ticker=bm_ticker,
        regime=regime,
        risk_multiplier=risk_mult,
        close_vs_ma200_pct=round(close_vs_ma200_pct, 4),
        excess_mom_12m=round(excess_mom_12m, 4),
        vol_20d_ann=round(vol_20d_ann, 4),
        explanation=explanation,
    )


def allocate_vol_scaled_weights(
    candidates: Sequence[QuantCheckResult],
    regime_state: Optional[MarketRegimeState] = None,
    target_annual_vol: float = 0.13,
    max_single_weight: float = 0.25,
) -> Dict[str, float]:
    """Allocate long-only volatility-scaled portfolio weights bounded by regime risk budget.

    Each passing asset receives an inverse-volatility weight proportional to
    `target_annual_vol / ewma_volatility`, capped at `max_single_weight`, and scaled so
    total portfolio exposure never exceeds `regime_state.risk_multiplier` (<= 1.0).
    """
    budget = regime_state.risk_multiplier if regime_state is not None else 1.0
    if budget <= 0.0 or not candidates:
        return {}

    eligible = [c for c in candidates if c.is_statistically_submartingale]
    if not eligible:
        return {}

    raw_weights: Dict[str, float] = {}
    for item in eligible:
        vol = item.ewma_volatility if (item.ewma_volatility and item.ewma_volatility > 0.0) else item.annualized_volatility
        if vol <= 0.0 or not np.isfinite(vol):
            continue
        w = min(max_single_weight, target_annual_vol / vol)
        raw_weights[item.ticker] = max(0.0, float(w))

    total_raw = sum(raw_weights.values())
    if total_raw <= 0.0:
        return {}

    # Scale down if sum exceeds regime risk budget; never lever above 1.0
    scale = min(1.0, budget / total_raw) if total_raw > budget else 1.0
    # When regime is SIDEWAYS (budget < 1.0), also scale individual caps proportionally
    if budget < 1.0 and total_raw <= budget:
        scale = budget

    return {ticker: round(w * scale, 4) for ticker, w in raw_weights.items() if w * scale > 1e-4}
