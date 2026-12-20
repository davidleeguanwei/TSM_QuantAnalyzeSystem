"""Layer 1: Historical & live USDTWD=X FX rate fetcher + unadjusted Close lookup helper.

Integrates with `.cache/market_data/fx_history/` local JSON caching and strictly uses
unadjusted `Close` prices (via `raw_dividend_fetcher`) for historical portfolio valuation
so explicit ledger `DIVIDEND` events are never double-counted.
"""

from __future__ import annotations

import json
import logging
import re
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import settings
from models.schemas import CurrencyType, MarketType
from services.raw_dividend_fetcher import (
    RawAssetHistory,
    fetch_raw_asset_history,
    normalize_dca_ticker,
)

logger = logging.getLogger(__name__)

DEFAULT_USDTWD_FALLBACK = 32.0
FX_SYMBOL_USDTWD = "USDTWD=X"

# In-memory cache for ticker -> display name lookups
_TICKER_NAME_CACHE: Dict[str, str] = {}
_TW_CHINESE_NAME_MAP: Optional[Dict[str, str]] = None

TWSE_NAMES_API = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_AVG_ALL"
TPEX_NAMES_API = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"


def has_cjk_characters(text: Optional[str]) -> bool:
    """Return True if `text` contains at least one CJK (Traditional/Simplified Chinese) character."""
    if not text:
        return False
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _load_or_fetch_tw_chinese_name_map(cache_dir: Optional[Path] = None) -> Dict[str, str]:
    """Load official TWSE + TPEx Traditional Chinese stock/ETF name mapping `{raw_code: 中文名稱}`.

    Uses official public TWSE / TPEx OpenAPI (no API key required) and caches locally in
    `.cache/market_data/tw_stock_names.json` so subsequent lookups are instantaneous.
    """
    global _TW_CHINESE_NAME_MAP
    if _TW_CHINESE_NAME_MAP is not None and _TW_CHINESE_NAME_MAP:
        return _TW_CHINESE_NAME_MAP

    cache_path = (cache_dir or settings.CACHE_DIR) / "tw_stock_names.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached:
                _TW_CHINESE_NAME_MAP = {str(k).strip().upper(): str(v).strip() for k, v in cached.items() if v}
                return _TW_CHINESE_NAME_MAP
        except Exception as exc:
            logger.debug("Ignoring invalid TW name cache %s: %s", cache_path, exc)

    mapping: Dict[str, str] = {}
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. Official TWSE (上市股票 + 上市 ETF)
    try:
        resp = requests.get(TWSE_NAMES_API, headers=headers, timeout=8)
        if resp.ok:
            rows = resp.json()
            if isinstance(rows, list):
                for row in rows:
                    code = str(row.get("Code", "")).strip().upper()
                    name = str(row.get("Name", "")).strip()
                    if code and name:
                        mapping[code] = name
    except Exception as exc:
        logger.debug("TWSE OpenAPI name lookup failed: %s", exc)

    # 2. Official TPEx (上櫃股票 + 上櫃 ETF，如 1565.TWO 精華、00937B.TWO 等)
    try:
        resp = requests.get(TPEX_NAMES_API, headers=headers, timeout=8)
        if resp.ok:
            rows = resp.json()
            if isinstance(rows, list):
                for row in rows:
                    code = str(row.get("SecuritiesCompanyCode", "")).strip().upper()
                    name = str(row.get("CompanyName", "")).strip()
                    if code and name and code not in mapping:
                        mapping[code] = name
    except Exception as exc:
        logger.debug("TPEx OpenAPI name lookup failed: %s", exc)

    if mapping:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to save TW name cache %s: %s", cache_path, exc)
        _TW_CHINESE_NAME_MAP = mapping

    return mapping


def _fx_cache_path(
    pair_symbol: str,
    start_date: str,
    end_date: str,
    cache_dir: Optional[Path] = None,
) -> Path:
    base = (cache_dir or settings.CACHE_DIR) / "fx_history"
    base.mkdir(parents=True, exist_ok=True)
    safe = pair_symbol.strip().upper().replace("=", "_").replace("/", "_")
    return base / f"{safe}_{start_date}_{end_date}.json"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=1, max=6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _download_fx_yf(pair_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download historical FX close series from yfinance."""
    # Fetch a 10-day buffer before start_date so early weekend/holiday lookups succeed
    buffered_start = (date.fromisoformat(start_date) - timedelta(days=10)).isoformat()
    end_dt = date.fromisoformat(end_date) + timedelta(days=2)
    ticker_obj = yf.Ticker(pair_symbol)
    df = ticker_obj.history(
        start=buffered_start,
        end=end_dt.isoformat(),
        auto_adjust=False,
        actions=False,
    )
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def fetch_usdtwd_history(
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Dict[str, float]:
    """Fetch daily historical USDTWD=X close rates as `{YYYY-MM-DD: rate}`.

    Results are cached under `.cache/market_data/fx_history/`.
    """
    cache_path = _fx_cache_path(FX_SYMBOL_USDTWD, start_date, end_date, cache_dir=cache_dir)
    if use_cache and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw:
                return {str(k): float(v) for k, v in raw.items() if float(v) > 0.0}
        except Exception as exc:
            logger.debug("Ignoring invalid FX cache %s: %s", cache_path, exc)

    rates: Dict[str, float] = {}
    try:
        df = _download_fx_yf(FX_SYMBOL_USDTWD, start_date=start_date, end_date=end_date)
        if not df.empty and "Close" in df.columns:
            df = df.copy()
            df["_date_str"] = pd.to_datetime(df.index).strftime("%Y-%m-%d")
            df = df.drop_duplicates(subset=["_date_str"], keep="last").sort_values("_date_str")
            for _, row in df.iterrows():
                val = float(row["Close"])
                if np.isfinite(val) and val > 0.0:
                    rates[str(row["_date_str"])] = round(val, 4)
    except Exception as exc:
        logger.warning("Failed to fetch USDTWD=X history (%s ~ %s): %s", start_date, end_date, exc)

    if use_cache and rates:
        try:
            cache_path.write_text(json.dumps(rates, indent=2, sort_keys=True), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to write FX cache %s: %s", cache_path, exc)

    return rates


def lookup_rate_on_or_before(
    series: Dict[str, float],
    target_date: str,
    fallback: Optional[float] = None,
) -> Optional[float]:
    """Return value on `target_date`, or the most recent earlier trading day if market was closed.

    If `target_date` precedes all available observations, falls back to the earliest available
    positive observation (or `fallback` if `series` is empty).
    """
    if not series:
        return fallback
    if target_date in series:
        return float(series[target_date])

    sorted_dates = sorted(series.keys())
    idx = bisect_right(sorted_dates, target_date) - 1
    if idx >= 0:
        return float(series[sorted_dates[idx]])
    # If target_date is earlier than the first cached bar, use earliest bar if available
    return float(series[sorted_dates[0]])


def get_fx_rate_to_twd(
    currency: CurrencyType,
    target_date: str,
    fx_series: Optional[Dict[str, float]] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> float:
    """Resolve the FX rate to TWD for `currency` on or immediately before `target_date`."""
    if currency == "TWD":
        return 1.0

    series = fx_series
    if series is None:
        dt = date.fromisoformat(target_date)
        start_d = (dt - timedelta(days=14)).isoformat()
        end_d = dt.isoformat()
        series = fetch_usdtwd_history(
            start_date=start_d,
            end_date=end_d,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    rate = lookup_rate_on_or_before(series, target_date, fallback=DEFAULT_USDTWD_FALLBACK)
    if rate is None or not np.isfinite(rate) or rate <= 0.0:
        return DEFAULT_USDTWD_FALLBACK
    return float(rate)


def fetch_unadjusted_close_and_splits_history(
    ticker: str,
    market: MarketType,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Tuple[str, str, Dict[str, float], Dict[str, float]]:
    """Fetch strictly UNADJUSTED daily Close prices `{YYYY-MM-DD: close}` AND `{YYYY-MM-DD: split_ratio}`.

    Returns `(normalized_ticker, asset_name, close_map, splits_map)`.
    """
    buffered_start = (date.fromisoformat(start_date) - timedelta(days=10)).isoformat()
    raw_hist: RawAssetHistory = fetch_raw_asset_history(
        ticker=ticker,
        market=market,
        start_date=buffered_start,
        end_date=end_date,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    close_map = {bar.date: float(bar.close) for bar in raw_hist.bars if bar.close > 0.0}
    splits_map = {bar.date: float(bar.stock_split) for bar in raw_hist.bars if bar.stock_split > 0.0}
    return raw_hist.ticker, raw_hist.name, close_map, splits_map


def fetch_unadjusted_close_history(
    ticker: str,
    market: MarketType,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Tuple[str, str, Dict[str, float]]:
    """Fetch strictly UNADJUSTED daily Close prices `{YYYY-MM-DD: close}` for a TW/US ticker.

    Returns `(normalized_ticker, asset_name, close_map)`.
    Uses a 10-day lookback buffer before `start_date` so holiday/weekend lookups succeed.
    """
    norm_t, name, close_map, _ = fetch_unadjusted_close_and_splits_history(
        ticker=ticker,
        market=market,
        start_date=start_date,
        end_date=end_date,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    return norm_t, name, close_map


def lookup_historical_close_on_or_before(
    ticker: str,
    market: MarketType,
    target_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Tuple[str, Optional[float]]:
    """Look up a single ticker's unadjusted Close on `target_date` (or nearest prior trading day)."""
    std_ticker = normalize_dca_ticker(ticker, market)
    dt = date.fromisoformat(target_date)
    start_d = (dt - timedelta(days=14)).isoformat()
    resolved_ticker, _, close_map = fetch_unadjusted_close_history(
        ticker=std_ticker,
        market=market,
        start_date=start_d,
        end_date=target_date,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    price = lookup_rate_on_or_before(close_map, target_date, fallback=None)
    return resolved_ticker, price


def lookup_ticker_name(ticker: str, market: MarketType, cache_dir: Optional[Path] = None) -> str:
    """Resolve human-readable stock/ETF name for a TW or US ticker (cached in-memory).

    For TW tickers, resolves official Traditional Chinese names from:
    1. Official TWSE & TPEx OpenAPI (no API key needed, cached locally)
    2. FinMind `TaiwanStockInfo` (if installed)
    3. yfinance `shortName` / `longName` fallback
    """
    std_ticker = normalize_dca_ticker(ticker, market)
    if std_ticker in _TICKER_NAME_CACHE:
        cached_val = _TICKER_NAME_CACHE[std_ticker]
        if market != "TW" or has_cjk_characters(cached_val):
            return cached_val

    resolved_name = std_ticker
    if market == "TW":
        raw_code = std_ticker.split(".")[0].strip().upper()
        # 1. Official TWSE / TPEx OpenAPI Traditional Chinese names
        tw_map = _load_or_fetch_tw_chinese_name_map(cache_dir=cache_dir)
        if raw_code in tw_map and tw_map[raw_code]:
            resolved_name = tw_map[raw_code]

        # 2. FinMind fallback if TWSE/TPEx missed
        if resolved_name == std_ticker:
            try:
                from services.tw_fetcher import _get_tw_stock_info_map

                info_map = _get_tw_stock_info_map()
                if raw_code in info_map and info_map[raw_code][1]:
                    resolved_name = info_map[raw_code][1]
            except Exception as exc:
                logger.debug("FinMind stock name lookup failed for %s: %s", std_ticker, exc)

    if resolved_name == std_ticker:
        try:
            info = yf.Ticker(std_ticker).info or {}
            yf_name = str(info.get("shortName") or info.get("longName") or "").strip()
            if yf_name:
                resolved_name = yf_name
        except Exception as exc:
            logger.debug("yfinance stock name lookup failed for %s: %s", std_ticker, exc)

    _TICKER_NAME_CACHE[std_ticker] = resolved_name
    return resolved_name
