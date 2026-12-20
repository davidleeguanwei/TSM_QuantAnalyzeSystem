"""Raw (unadjusted) OHLCV + independent historical Dividends & Stock Splits fetcher for DCA backtesting.

Strictly uses `auto_adjust=False, actions=True` so that dividend cash flows and stock splits
are modeled as explicit point-in-time accounting events (DRIP), NEVER approximated via Adj Close.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import settings
from models.schemas import MarketType

logger = logging.getLogger(__name__)


class RawMarketBar(BaseModel):
    """Single trading day raw (unadjusted) bar with explicit dividend & split actions."""

    date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float  # Strictly UNADJUSTED raw market close price
    volume: int = 0
    dividend: float = 0.0  # Cash dividend per share on ex-dividend date
    stock_split: float = 0.0  # Split ratio on split date (e.g., 10.0 for 10-for-1; 0.0 if none)


class RawAssetHistory(BaseModel):
    """Container for a single asset's raw (dividend-unadjusted) OHLCV + corporate actions history."""

    ticker: str
    name: str
    market: MarketType
    prices_are_split_adjusted: bool = Field(
        default=True,
        description="True 表示價格與股息已依拆股還原但未還原配息 (yfinance auto_adjust=False 標準行為)，避免拆股重複乘倍。",
    )
    bars: List[RawMarketBar] = Field(default_factory=list)


def _raw_cache_path(ticker: str, start_date: str, end_date: str, cache_dir: Optional[Path] = None) -> Path:
    base = (cache_dir or settings.CACHE_DIR) / "dca_raw_history"
    base.mkdir(parents=True, exist_ok=True)
    safe = ticker.strip().upper().replace("/", "_").replace("\\", "_")
    return base / f"{safe}_{start_date}_{end_date}.json"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _download_raw_yf(std_ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch unadjusted OHLCV + Dividends + Stock Splits from yfinance."""
    # yfinance end is exclusive; add 2 calendar days so end_date itself is included
    end_dt = date.fromisoformat(end_date) + timedelta(days=2)
    ticker_obj = yf.Ticker(std_ticker)
    df = ticker_obj.history(
        start=start_date,
        end=end_dt.isoformat(),
        auto_adjust=False,
        actions=True,
    )
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


def normalize_dca_ticker(ticker: str, market: MarketType) -> str:
    """Normalize TW numeric codes to .TW if suffix omitted; uppercase US tickers."""
    cleaned = ticker.strip().upper()
    if market == "TW" and not (cleaned.endswith(".TW") or cleaned.endswith(".TWO")):
        return f"{cleaned}.TW"
    return cleaned


def fetch_raw_asset_history(
    ticker: str,
    market: MarketType,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> RawAssetHistory:
    """Fetch and locally cache raw unadjusted prices + dividends + splits for [start_date, end_date]."""
    std_ticker = normalize_dca_ticker(ticker, market)
    cache_path = _raw_cache_path(std_ticker, start_date, end_date, cache_dir=cache_dir)

    if use_cache and cache_path.exists():
        try:
            return RawAssetHistory.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Ignoring invalid raw DCA cache %s: %s", cache_path, exc)

    df = _download_raw_yf(std_ticker, start_date=start_date, end_date=end_date)
    if df.empty and market == "TW" and std_ticker.endswith(".TW"):
        # Fallback to TPEx (.TWO) if TWSE returned empty
        alt_ticker = std_ticker[:-3] + ".TWO"
        df = _download_raw_yf(alt_ticker, start_date=start_date, end_date=end_date)
        if not df.empty:
            std_ticker = alt_ticker

    if df.empty:
        return RawAssetHistory(ticker=std_ticker, name=std_ticker, market=market, bars=[])

    # Normalize index to YYYY-MM-DD strings
    df = df.copy()
    df["_date_str"] = pd.to_datetime(df.index).strftime("%Y-%m-%d")
    df = df[(df["_date_str"] >= start_date) & (df["_date_str"] <= end_date)]
    df = df.drop_duplicates(subset=["_date_str"], keep="last").sort_values("_date_str")

    bars: List[RawMarketBar] = []
    for _, row in df.iterrows():
        close_v = float(row.get("Close", np.nan))
        if not np.isfinite(close_v) or close_v <= 0.0:
            continue
        open_v = float(row.get("Open", close_v))
        if not np.isfinite(open_v) or open_v <= 0.0:
            open_v = close_v
        high_v = float(row.get("High", max(open_v, close_v)))
        if not np.isfinite(high_v) or high_v <= 0.0:
            high_v = max(open_v, close_v)
        low_v = float(row.get("Low", min(open_v, close_v)))
        if not np.isfinite(low_v) or low_v <= 0.0:
            low_v = min(open_v, close_v)
        vol_raw = row.get("Volume", 0)
        vol_v = int(vol_raw) if pd.notna(vol_raw) and np.isfinite(float(vol_raw)) else 0
        div_raw = row.get("Dividends", 0.0)
        div_v = float(div_raw) if pd.notna(div_raw) and np.isfinite(float(div_raw)) and float(div_raw) > 0.0 else 0.0
        sp_raw = row.get("Stock Splits", 0.0)
        sp_v = float(sp_raw) if pd.notna(sp_raw) and np.isfinite(float(sp_raw)) and float(sp_raw) > 0.0 else 0.0

        bars.append(
            RawMarketBar(
                date=str(row["_date_str"]),
                open=round(open_v, 6),
                high=round(high_v, 6),
                low=round(low_v, 6),
                close=round(close_v, 6),
                volume=max(0, vol_v),
                dividend=round(div_v, 6),
                stock_split=round(sp_v, 6),
            )
        )

    asset_name = std_ticker
    try:
        info = yf.Ticker(std_ticker).info or {}
        asset_name = str(info.get("shortName") or info.get("longName") or std_ticker)
    except Exception:
        pass

    history = RawAssetHistory(ticker=std_ticker, name=asset_name, market=market, bars=bars)
    if use_cache and bars:
        cache_path.write_text(history.model_dump_json(indent=2), encoding="utf-8")
    return history


def fetch_raw_portfolio_histories(
    allocation: Dict[str, float],
    market: MarketType,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Dict[str, RawAssetHistory]:
    """Fetch raw unadjusted histories for all tickers in a DCA allocation dictionary."""
    result: Dict[str, RawAssetHistory] = {}
    for raw_ticker in allocation:
        hist = fetch_raw_asset_history(
            ticker=raw_ticker,
            market=market,
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        result[raw_ticker] = hist
    return result
