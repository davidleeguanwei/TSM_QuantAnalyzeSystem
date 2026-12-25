"""Stage 1 Taiwan stock (TWSE / TPEx) market data fetcher with adjusted close prices."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import settings
from models.exceptions import InsufficientDataError
from models.schemas import PricePoint, StockRawBundle
from services.cache import load_cached_bundle, save_cached_bundle
from services.data_cleaner import sanitize_price_points
from services.web_searcher import search_stock_news

logger = logging.getLogger(__name__)

MIN_TRADING_DAYS = 60
PRICE_JUMP_WARNING_THRESHOLD = 0.15

# In-memory cache for FinMind TaiwanStockInfo lookup: code -> (suffix, chinese_name)
_TW_STOCK_INFO_CACHE: Optional[Dict[str, Tuple[str, str]]] = None


def _strip_tw_suffix(ticker: str) -> Tuple[str, Optional[str]]:
    """Split a Taiwan ticker into (raw_code, existing_suffix_or_None)."""
    cleaned = ticker.strip().upper()
    match = re.match(r"^([0-9A-Z]+)\.(TWO|TW)$", cleaned)
    if match:
        return match.group(1), f".{match.group(2)}"
    return cleaned, None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_yf_history(std_ticker: str, lookback_days: int = 365) -> pd.DataFrame:
    """Fetch adjusted OHLCV history from yfinance with exponential backoff retry."""
    ticker_obj = yf.Ticker(std_ticker)
    if lookback_days == 365:
        df = ticker_obj.history(period="1y", auto_adjust=True)
    else:
        start_date = (date.today() - timedelta(days=lookback_days)).isoformat()
        df = ticker_obj.history(start=start_date, auto_adjust=True)
    return df if isinstance(df, pd.DataFrame) else pd.DataFrame()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_finmind_stock_info() -> pd.DataFrame:
    """Fetch TaiwanStockInfo table from FinMind (skipped when FINMIND_TOKEN is unset to save RAM)."""
    if not settings.FINMIND_TOKEN:
        return pd.DataFrame()
    from FinMind.data import DataLoader  # type: ignore[import-not-found]

    dl = DataLoader()
    dl.login_by_token(api_token=settings.FINMIND_TOKEN)
    return dl.taiwan_stock_info()


def _get_tw_stock_info_map() -> Dict[str, Tuple[str, str]]:
    """Return cached mapping of raw Taiwan stock code -> (suffix, chinese_name).

    Skips heavy FinMind DataLoader import when FINMIND_TOKEN is unset to keep memory
    usage well within Streamlit Community Cloud's 1 GB container limit.
    """
    global _TW_STOCK_INFO_CACHE
    if _TW_STOCK_INFO_CACHE is not None:
        return _TW_STOCK_INFO_CACHE

    mapping: Dict[str, Tuple[str, str]] = {}
    try:
        info_df = _fetch_finmind_stock_info()
        if isinstance(info_df, pd.DataFrame) and not info_df.empty:
            for _, row in info_df.iterrows():
                code = str(row.get("stock_id", "")).strip().upper()
                name = str(row.get("stock_name", "")).strip()
                market_type = str(row.get("type", "")).strip().lower()
                if not code:
                    continue
                suffix = ".TWO" if market_type == "tpex" else ".TW"
                if code not in mapping:
                    mapping[code] = (suffix, name)
    except Exception as exc:
        logger.warning("FinMind TaiwanStockInfo lookup failed; will fall back to yfinance: %s", exc)

    if not mapping:
        try:
            from services.fx_fetcher import _load_or_fetch_tw_chinese_name_map

            for code, zh_name in _load_or_fetch_tw_chinese_name_map().items():
                if code and zh_name and code not in mapping:
                    mapping[code] = (".TW", zh_name)
        except Exception as exc:
            logger.debug("Lightweight TWSE/TPEx name map unavailable: %s", exc)

    _TW_STOCK_INFO_CACHE = mapping
    return mapping


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_finmind_adjusted_history(raw_code: str, lookback_days: int = 365) -> pd.DataFrame:
    """Fallback fetcher using FinMind TaiwanStockPrice + TaiwanStockDividendResult."""
    from FinMind.data import DataLoader  # type: ignore[import-not-found]

    dl = DataLoader()
    if settings.FINMIND_TOKEN:
        dl.login_by_token(api_token=settings.FINMIND_TOKEN)

    start_date = (date.today() - timedelta(days=lookback_days)).isoformat()
    price_df = dl.taiwan_stock_daily(stock_id=raw_code, start_date=start_date)
    if not isinstance(price_df, pd.DataFrame) or price_df.empty:
        return pd.DataFrame()

    df = price_df.rename(
        columns={
            "open": "Open",
            "max": "High",
            "min": "Low",
            "close": "Close",
            "Trading_Volume": "Volume",
        }
    ).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")

    # Apply dividend adjustment factors when dividend results are available
    try:
        div_df = dl.taiwan_stock_dividend_result(stock_id=raw_code, start_date=start_date)
        if isinstance(div_df, pd.DataFrame) and not div_df.empty:
            for _, row in div_df.iterrows():
                raw_ex_date = row.get("date")
                if raw_ex_date is None:
                    continue
                ex_date = pd.to_datetime(str(raw_ex_date))
                before_p = float(row.get("before_price", 0) or 0)
                after_p = float(row.get("after_price", 0) or 0)
                if before_p > 0 and after_p > 0:
                    factor = after_p / before_p
                    mask = df.index < ex_date
                    for col in ("Open", "High", "Low", "Close"):
                        df.loc[mask, col] = df.loc[mask, col] * factor
    except Exception as exc:
        logger.warning("FinMind dividend adjustment skipped for %s: %s", raw_code, exc)

    return df[["Open", "High", "Low", "Close", "Volume"]]


def resolve_tw_ticker(ticker: str, lookback_days: int = 365) -> Tuple[str, str, Optional[pd.DataFrame]]:
    """Resolve raw Taiwan ticker into (std_ticker, chinese_name, optional_prefetched_df)."""
    raw_code, existing_suffix = _strip_tw_suffix(ticker)
    info_map = _get_tw_stock_info_map()

    if existing_suffix is not None:
        std_ticker = f"{raw_code}{existing_suffix}"
        name = info_map.get(raw_code, (existing_suffix, ""))[1]
        return std_ticker, name, None

    if raw_code in info_map:
        suffix, name = info_map[raw_code]
        return f"{raw_code}{suffix}", name, None

    # Dynamic probe via yfinance: try .TW (TWSE) first, then .TWO (TPEx)
    for suffix in (".TW", ".TWO"):
        candidate = f"{raw_code}{suffix}"
        try:
            df = _fetch_yf_history(candidate, lookback_days=lookback_days)
            if not df.empty:
                return candidate, "", df
        except Exception as exc:
            logger.debug("Probe %s failed: %s", candidate, exc)

    return f"{raw_code}.TW", "", None


def _clean_price_dataframe(df: pd.DataFrame, ticker: str) -> List[PricePoint]:
    """Clean OHLCV DataFrame into sorted PricePoint list and warn on >15% single-day jumps."""
    if df is None or df.empty:
        return []

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required_cols):
        return []

    cleaned = df[required_cols].dropna().copy()
    cleaned = cleaned[cleaned["Volume"] > 0]
    if cleaned.empty:
        return []

    # Normalize index to YYYY-MM-DD strings and sort ascending
    idx_dates = pd.to_datetime(cleaned.index).strftime("%Y-%m-%d")
    cleaned = cleaned.assign(_date_str=idx_dates)
    cleaned = cleaned.drop_duplicates(subset=["_date_str"], keep="last")
    cleaned = cleaned.sort_values("_date_str", ascending=True)

    points: List[PricePoint] = []
    prev_close: Optional[float] = None
    for _, row in cleaned.iterrows():
        close_val = float(row["Close"])
        date_str = str(row["_date_str"])

        if prev_close is not None and prev_close > 0:
            pct_change = (close_val - prev_close) / prev_close
            if abs(pct_change) > PRICE_JUMP_WARNING_THRESHOLD:
                logger.warning(
                    "Abnormal single-day price move detected for %s on %s: %.2f%% "
                    "(prev=%.4f, curr=%.4f). Verify ex-dividend adjustment or capital reduction.",
                    ticker,
                    date_str,
                    pct_change * 100.0,
                    prev_close,
                    close_val,
                )

        points.append(
            PricePoint(
                date=date_str,
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=close_val,
                volume=int(row["Volume"]),
            )
        )
        prev_close = close_val

    return sanitize_price_points(points, ticker=ticker)


def _resolve_yf_name(std_ticker: str) -> str:
    """Best-effort stock name lookup from yfinance info."""
    try:
        info = yf.Ticker(std_ticker).info or {}
        return str(info.get("shortName") or info.get("longName") or std_ticker)
    except Exception:
        return std_ticker


def fetch_tw_stock(
    ticker: str,
    lookback_days: int = 365,
    fetch_news: bool = True,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> StockRawBundle:
    """Fetch adjusted Taiwan stock OHLCV and optional F_t news into StockRawBundle."""
    raw_code, existing_suffix = _strip_tw_suffix(ticker)

    # Quick cache hit check when suffix is already known
    if use_cache and existing_suffix is not None:
        cached = load_cached_bundle(f"{raw_code}{existing_suffix}", cache_dir=cache_dir)
        if cached is not None:
            if not fetch_news or cached.news_snippets:
                return cached
            cached.news_snippets = search_stock_news(
                ticker=cached.ticker,
                name=cached.name,
                market="TW",
            )
            save_cached_bundle(cached, cache_dir=cache_dir)
            return cached

    std_ticker, stock_name, prefetched_df = resolve_tw_ticker(ticker, lookback_days=lookback_days)

    if use_cache:
        cached = load_cached_bundle(std_ticker, cache_dir=cache_dir)
        if cached is not None:
            if not fetch_news or cached.news_snippets:
                return cached
            cached.news_snippets = search_stock_news(
                ticker=cached.ticker,
                name=cached.name,
                market="TW",
            )
            save_cached_bundle(cached, cache_dir=cache_dir)
            return cached

    df = prefetched_df
    if df is None:
        try:
            df = _fetch_yf_history(std_ticker, lookback_days=lookback_days)
        except Exception as exc:
            logger.warning("yfinance failed for %s: %s; attempting FinMind fallback.", std_ticker, exc)
            df = pd.DataFrame()

    if df is None or df.empty:
        try:
            df = _fetch_finmind_adjusted_history(raw_code, lookback_days=lookback_days)
        except Exception as exc:
            logger.warning("FinMind fallback failed for %s: %s", raw_code, exc)
            df = pd.DataFrame()

    prices = _clean_price_dataframe(df, ticker=std_ticker)
    if len(prices) < MIN_TRADING_DAYS:
        raise InsufficientDataError(
            f"Insufficient valid trading days for {std_ticker}: "
            f"got {len(prices)}, minimum required is {MIN_TRADING_DAYS}."
        )

    if not stock_name:
        stock_name = _resolve_yf_name(std_ticker)

    news_snippets: List[str] = []
    if fetch_news:
        news_snippets = search_stock_news(
            ticker=std_ticker,
            name=stock_name,
            market="TW",
        )

    bundle = StockRawBundle(
        ticker=std_ticker,
        name=stock_name,
        market="TW",
        prices=prices,
        news_snippets=news_snippets,
    )

    if use_cache:
        save_cached_bundle(bundle, cache_dir=cache_dir)

    return bundle
