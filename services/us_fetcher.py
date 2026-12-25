"""Stage 1 US stock (NYSE / NASDAQ) market data fetcher with adjusted close prices."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from models.exceptions import InsufficientDataError
from models.schemas import PricePoint, StockRawBundle
from services.cache import load_cached_bundle, save_cached_bundle
from services.data_cleaner import sanitize_price_points
from services.web_searcher import search_stock_news

logger = logging.getLogger(__name__)

MIN_TRADING_DAYS = 60


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_us_yf_data(std_ticker: str, lookback_days: int = 365) -> Tuple[pd.DataFrame, str]:
    """Fetch adjusted OHLCV history and company shortName from yfinance with retry."""
    ticker_obj = yf.Ticker(std_ticker)
    if lookback_days == 365:
        df = ticker_obj.history(period="1y", auto_adjust=True)
    else:
        start_date = (date.today() - timedelta(days=lookback_days)).isoformat()
        df = ticker_obj.history(start=start_date, auto_adjust=True)

    company_name = std_ticker
    try:
        info = ticker_obj.info or {}
        company_name = str(info.get("shortName") or info.get("longName") or std_ticker)
    except Exception as exc:
        logger.warning("Failed to fetch yfinance company info for %s: %s", std_ticker, exc)

    return (df if isinstance(df, pd.DataFrame) else pd.DataFrame()), company_name


def _clean_us_price_dataframe(df: pd.DataFrame, ticker: str = "") -> List[PricePoint]:
    """Drop NaN / zero-volume rows, normalize dates, enforce OHLC invariants & guard bad ticks."""
    if df is None or df.empty:
        return []

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required_cols):
        return []

    cleaned = df[required_cols].dropna().copy()
    cleaned = cleaned[cleaned["Volume"] > 0]
    if cleaned.empty:
        return []

    idx_dates = pd.to_datetime(cleaned.index).strftime("%Y-%m-%d")
    cleaned = cleaned.assign(_date_str=idx_dates)
    cleaned = cleaned.drop_duplicates(subset=["_date_str"], keep="last")
    cleaned = cleaned.sort_values("_date_str", ascending=True)

    raw_points = [
        PricePoint(
            date=str(row["_date_str"]),
            open=float(row["Open"]),
            high=float(row["High"]),
            low=float(row["Low"]),
            close=float(row["Close"]),
            volume=int(row["Volume"]),
        )
        for _, row in cleaned.iterrows()
    ]
    return sanitize_price_points(raw_points, ticker=ticker)


def fetch_us_stock(
    ticker: str,
    lookback_days: int = 365,
    fetch_news: bool = True,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> StockRawBundle:
    """Fetch adjusted US stock OHLCV and optional F_t news into StockRawBundle."""
    std_ticker = ticker.strip().upper()

    if use_cache:
        cached = load_cached_bundle(std_ticker, cache_dir=cache_dir)
        if cached is not None:
            if not fetch_news or cached.news_snippets:
                return cached
            cached.news_snippets = search_stock_news(
                ticker=cached.ticker,
                name=cached.name,
                market="US",
            )
            save_cached_bundle(cached, cache_dir=cache_dir)
            return cached

    df, company_name = _fetch_us_yf_data(std_ticker, lookback_days=lookback_days)
    prices = _clean_us_price_dataframe(df, ticker=std_ticker)

    if len(prices) < MIN_TRADING_DAYS:
        raise InsufficientDataError(
            f"Insufficient valid trading days for {std_ticker}: "
            f"got {len(prices)}, minimum required is {MIN_TRADING_DAYS}."
        )

    news_snippets: List[str] = []
    if fetch_news:
        news_snippets = search_stock_news(
            ticker=std_ticker,
            name=company_name,
            market="US",
        )

    bundle = StockRawBundle(
        ticker=std_ticker,
        name=company_name,
        market="US",
        prices=prices,
        news_snippets=news_snippets,
    )

    if use_cache:
        save_cached_bundle(bundle, cache_dir=cache_dir)

    return bundle
