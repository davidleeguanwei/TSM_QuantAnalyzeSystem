"""Zero-Lookahead 5-Year Dynamic Fair Value Backtest & 1-Year Hit Rate Engine (SPEC 3.4).

Strict Point-in-Time invariants:
- At every weekly sample date t (every 5 trading days over the past ~5 years / 1,260 days),
  only prices <= t, dividends <= t, and financial records with `filing_date <= t` are visible.
- `allow_forward_estimates` is strictly False during historical simulation.
- Forward 1-year hit check inspects `[t+1, t+252]`:
    * Undervalued (`close(t) < fair_value(t)`): Hit if `max(High[t+1..t+252]) >= fair_value(t)`
    * Overvalued  (`close(t) > fair_value(t)`): Hit if `min(Low[t+1..t+252])  <= fair_value(t)`
- Samples within the most recent 252 trading days are excluded from the hit-rate denominator
  (`status = "PENDING"`) while remaining visible on the 5-year fair-value chart.
"""

from __future__ import annotations

import math
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from engines.valuation_engine import (
    TRADING_DAYS_PER_YEAR,
    GrowthProfileType,
    TickerFundamentalsBundle,
    _repair_tw_split_discontinuities,
    compute_dynamic_fair_value,
)


class FairValueBacktestPoint(BaseModel):
    """Single weekly historical evaluation checkpoint."""

    date: str
    close: float
    fair_value: float
    undervalued_price: float
    overvalued_price: float
    signal: Literal["UNDERVALUED", "OVERVALUED", "FAIR"]
    status: Literal["HIT", "MISS", "PENDING"]
    model_name: str = ""
    basis_note: str = ""
    hit_date: Optional[str] = None
    extreme_price_1y: Optional[float] = None  # Max High if undervalued, Min Low if overvalued


class FairValueBacktestReport(BaseModel):
    """Aggregated 5-year fair value backtest report with 1-year hit rate."""

    symbol: str
    market: str
    profile: GrowthProfileType
    total_samples: int = 0
    evaluated_samples: int = 0  # Only samples with >= 252 future trading days
    hit_samples: int = 0
    miss_samples: int = 0
    pending_samples: int = 0
    hit_rate: Optional[float] = None  # hit_samples / evaluated_samples
    undervalued_evaluated: int = 0
    undervalued_hits: int = 0
    overvalued_evaluated: int = 0
    overvalued_hits: int = 0
    points: List[FairValueBacktestPoint] = Field(default_factory=list)


def run_fair_value_5y_backtest(
    bundle: TickerFundamentalsBundle,
    profile: GrowthProfileType,
    step_days: int = 5,
    lookback_years: int = 5,
    horizon_days: int = TRADING_DAYS_PER_YEAR,
) -> FairValueBacktestReport:
    """Run strictly zero-lookahead weekly fair value backtest over the past 5 years."""
    bars = _repair_tw_split_discontinuities(bundle.bars) if bundle.market == "TW" else bundle.bars
    n = len(bars)
    if n < 60:
        return FairValueBacktestReport(symbol=bundle.symbol, market=bundle.market, profile=profile)

    max_lookback = lookback_years * TRADING_DAYS_PER_YEAR
    start_idx = max(30, n - max_lookback)

    sample_indices = list(range(start_idx, n, max(1, step_days)))
    if sample_indices and sample_indices[-1] != n - 1:
        sample_indices.append(n - 1)

    # Pre-extract High / Low arrays for fast O(252) forward hit checks
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    dates = [b.date for b in bars]

    points: List[FairValueBacktestPoint] = []
    evaluated = 0
    hits = 0
    misses = 0
    pending = 0
    uv_eval = 0
    uv_hits = 0
    ov_eval = 0
    ov_hits = 0

    for idx in sample_indices:
        bar_t = bars[idx]
        bars_up_to_t = bars[: idx + 1]

        # Strictly zero-lookahead: allow_forward_estimates=False & records filtered by filing_date <= bar_t.date
        val = compute_dynamic_fair_value(
            profile=profile,
            asset_type=bundle.asset_type,
            bars_up_to_t=bars_up_to_t,
            records=bundle.quarterly_records,
            as_of_date=bar_t.date,
            forward_eps=None,
            forward_eps_growth_pct=None,
            allow_forward_estimates=False,
        )
        if val.fair_value is None or not math.isfinite(val.fair_value) or val.fair_value <= 0:
            continue

        fv = val.fair_value
        close_t = bar_t.close

        if close_t < fv:
            signal: Literal["UNDERVALUED", "OVERVALUED", "FAIR"] = "UNDERVALUED"
        elif close_t > fv:
            signal = "OVERVALUED"
        else:
            signal = "FAIR"

        # Check if full 1-year (252 trading days) observation window has elapsed
        if idx + horizon_days < n:
            evaluated += 1
            fwd_start = idx + 1
            fwd_end = idx + horizon_days + 1  # exclusive -> covers [t+1, t+252]

            hit_flag = False
            hit_dt: Optional[str] = None
            extreme_px: Optional[float] = None

            if signal == "UNDERVALUED":
                uv_eval += 1
                fwd_highs = highs[fwd_start:fwd_end]
                extreme_px = max(fwd_highs)
                if extreme_px >= fv:
                    hit_flag = True
                    uv_hits += 1
                    for k in range(fwd_start, fwd_end):
                        if highs[k] >= fv:
                            hit_dt = dates[k]
                            break
            elif signal == "OVERVALUED":
                ov_eval += 1
                fwd_lows = lows[fwd_start:fwd_end]
                extreme_px = min(fwd_lows)
                if extreme_px <= fv:
                    hit_flag = True
                    ov_hits += 1
                    for k in range(fwd_start, fwd_end):
                        if lows[k] <= fv:
                            hit_dt = dates[k]
                            break
            else:
                hit_flag = True
                hit_dt = bar_t.date
                extreme_px = close_t

            if hit_flag:
                hits += 1
                status: Literal["HIT", "MISS", "PENDING"] = "HIT"
            else:
                misses += 1
                status = "MISS"
        else:
            pending += 1
            status = "PENDING"
            hit_dt = None
            extreme_px = None

        points.append(
            FairValueBacktestPoint(
                date=bar_t.date,
                close=round(close_t, 2),
                fair_value=round(fv, 2),
                undervalued_price=val.undervalued_price if val.undervalued_price is not None else round(fv * 0.85, 2),
                overvalued_price=val.overvalued_price if val.overvalued_price is not None else round(fv * 1.15, 2),
                signal=signal,
                status=status,
                model_name=val.model_name,
                basis_note=val.basis_note,
                hit_date=hit_dt,
                extreme_price_1y=round(extreme_px, 2) if extreme_px is not None else None,
            )
        )

    hit_rate = (hits / evaluated) if evaluated > 0 else None
    return FairValueBacktestReport(
        symbol=bundle.symbol,
        market=bundle.market,
        profile=profile,
        total_samples=len(points),
        evaluated_samples=evaluated,
        hit_samples=hits,
        miss_samples=misses,
        pending_samples=pending,
        hit_rate=hit_rate,
        undervalued_evaluated=uv_eval,
        undervalued_hits=uv_hits,
        overvalued_evaluated=ov_eval,
        overvalued_hits=ov_hits,
        points=points,
    )
