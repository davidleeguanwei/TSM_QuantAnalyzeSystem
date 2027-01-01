"""Point-in-Time Dynamic Risk-Free Rate Provider (US ^IRX 13W T-Bill & TW CBC Rate).

Zero look-ahead design:
- US market: Uses daily 13-week US Treasury Bill annualized yield (`^IRX`), cached locally
  under `.cache/market_data/us_irx_history.json` (auto-refreshed if > 7 days stale),
  falling back cleanly to the latest static baseline if offline.
- TW market: Uses official Central Bank of the Republic of China (Taiwan) rediscount rate
  effective-date schedule (cbc.gov.tw, 2016-2026, latest 2.125% effective 2026-12-18).
"""

from __future__ import annotations

import json
import logging
import time
from bisect import bisect_right
from pathlib import Path
from typing import List, Optional, Tuple

from models.schemas import MarketType

logger = logging.getLogger(__name__)

# Official Taiwan Central Bank (CBC) Rediscount Rate effective dates (sorted ascending)
# Source: https://www.cbc.gov.tw/ (2007-2026)
TW_CBC_REDISCOUNT_SCHEDULE: List[Tuple[str, float]] = [
    ("2007-12-21", 0.03375),
    ("2008-03-28", 0.03500),
    ("2008-06-27", 0.03625),
    ("2008-09-26", 0.03500),
    ("2008-10-09", 0.03250),
    ("2008-10-30", 0.03000),
    ("2008-11-10", 0.02750),
    ("2008-12-12", 0.02000),
    ("2009-01-08", 0.01500),
    ("2009-02-19", 0.01250),
    ("2010-06-25", 0.01375),
    ("2010-10-01", 0.01500),
    ("2010-12-31", 0.01625),
    ("2011-04-01", 0.01750),
    ("2011-07-01", 0.01875),
    ("2015-09-25", 0.01750),
    ("2015-12-18", 0.01625),
    ("2016-03-25", 0.01500),
    ("2016-07-01", 0.01375),
    ("2020-03-20", 0.01125),
    ("2022-03-18", 0.01375),
    ("2022-06-17", 0.01500),
    ("2022-09-23", 0.01625),
    ("2022-12-16", 0.01750),
    ("2023-03-24", 0.01875),
    ("2024-03-22", 0.02000),
    ("2026-12-18", 0.02125),
]

DEFAULT_FALLBACK_RF_US: float = 0.04307
DEFAULT_FALLBACK_RF_TW: float = TW_CBC_REDISCOUNT_SCHEDULE[-1][1]

_US_IRX_CACHE_PATH = Path(".cache/market_data/us_irx_history.json")
_CACHE_TTL_SECONDS = 7 * 86400  # Refresh weekly

# In-memory cache: (dates, rates, loaded_ts)
_MEM_US_IRX: Optional[Tuple[List[str], List[float], float]] = None


def _load_us_irx_series(allow_network: bool = True) -> Tuple[List[str], List[float]]:
    """Load cached US ^IRX daily yield series, refreshing from yfinance when stale."""
    global _MEM_US_IRX

    now = time.time()
    if _MEM_US_IRX is not None and (now - _MEM_US_IRX[2]) < 3600:
        return _MEM_US_IRX[0], _MEM_US_IRX[1]

    # Try local cache first
    cached_dates: List[str] = []
    cached_rates: List[float] = []
    cache_fresh = False
    if _US_IRX_CACHE_PATH.exists():
        try:
            mtime = _US_IRX_CACHE_PATH.stat().st_mtime
            raw = json.loads(_US_IRX_CACHE_PATH.read_text(encoding="utf-8"))
            cached_dates = list(raw.get("dates", []))
            cached_rates = [float(x) for x in raw.get("rates", [])]
            if cached_dates and len(cached_dates) == len(cached_rates):
                has_long_history = cached_dates[0] <= "2000-01-31"
                cache_fresh = has_long_history and ((now - mtime) < _CACHE_TTL_SECONDS)
        except Exception as exc:
            logger.debug("Failed to read cached ^IRX file: %s", exc)

    if cache_fresh:
        _MEM_US_IRX = (cached_dates, cached_rates, now)
        return cached_dates, cached_rates

    if allow_network:
        try:
            import yfinance as yf

            df = yf.download("^IRX", start="1990-01-01", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                close_col = df["Close"]
                if hasattr(close_col, "columns"):
                    close_col = close_col.iloc[:, 0]
                close_col = close_col.dropna()
                dates = [idx.strftime("%Y-%m-%d") for idx in close_col.index]
                rates = [max(0.0, float(v) / 100.0) for v in close_col.values]
                if dates:
                    _US_IRX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                    _US_IRX_CACHE_PATH.write_text(
                        json.dumps({"dates": dates, "rates": rates}),
                        encoding="utf-8",
                    )
                    _MEM_US_IRX = (dates, rates, now)
                    return dates, rates
        except Exception as exc:
            logger.debug("Unable to refresh ^IRX from yfinance (falling back): %s", exc)

    if cached_dates:
        _MEM_US_IRX = (cached_dates, cached_rates, now)
        return cached_dates, cached_rates

    return [], []


def get_pit_risk_free_rate(
    as_of_date: Optional[str],
    market: MarketType,
    fallback_tw: float = DEFAULT_FALLBACK_RF_TW,
    fallback_us: float = DEFAULT_FALLBACK_RF_US,
    allow_network: bool = True,
) -> float:
    """Return annualized risk-free rate strictly known on or before `as_of_date`."""
    if market == "TW":
        if not as_of_date:
            return TW_CBC_REDISCOUNT_SCHEDULE[-1][1]
        dates = [d for d, _ in TW_CBC_REDISCOUNT_SCHEDULE]
        idx = bisect_right(dates, as_of_date) - 1
        return TW_CBC_REDISCOUNT_SCHEDULE[max(0, idx)][1]

    irx_dates, irx_rates = _load_us_irx_series(allow_network=allow_network)
    if not irx_dates:
        return fallback_us
    if not as_of_date:
        return irx_rates[-1]
    idx = bisect_right(irx_dates, as_of_date) - 1
    if idx < 0:
        return irx_rates[0]
    return irx_rates[idx]


def get_latest_rf_info(market: MarketType, allow_network: bool = True) -> Tuple[float, str, str]:
    """Return (annualized_rate, source_label, effective_date) for UI display."""
    if market == "TW":
        eff_date, rate = TW_CBC_REDISCOUNT_SCHEDULE[-1]
        return rate, "央行重貼現率", eff_date

    irx_dates, irx_rates = _load_us_irx_series(allow_network=allow_network)
    if irx_dates:
        return irx_rates[-1], "美國13週國庫券 ^IRX", irx_dates[-1]
    return DEFAULT_FALLBACK_RF_US, "美債基準(離線預設)", "static"
