"""Local JSON file cache helper for Stage 1 market data ingestion."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

from config import settings
from models.schemas import StockRawBundle

logger = logging.getLogger(__name__)


def get_cache_path(
    ticker: str,
    cache_date: Optional[date] = None,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Build the daily JSON cache file path: .cache/market_data/{ticker}_{YYYY-MM-DD}.json."""
    target_dir = cache_dir or settings.CACHE_DIR
    target_date = cache_date or date.today()
    safe_ticker = ticker.strip().upper().replace("/", "_").replace("\\", "_")
    return target_dir / f"{safe_ticker}_{target_date.isoformat()}.json"


def load_cached_bundle(
    ticker: str,
    cache_date: Optional[date] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[StockRawBundle]:
    """Load today's cached StockRawBundle if it exists and is valid."""
    path = get_cache_path(ticker=ticker, cache_date=cache_date, cache_dir=cache_dir)
    if not path.exists():
        return None
    try:
        raw_json = path.read_text(encoding="utf-8")
        return StockRawBundle.model_validate_json(raw_json)
    except Exception as exc:
        logger.warning("Failed to load cache %s: %s", path, exc)
        return None


def save_cached_bundle(
    bundle: StockRawBundle,
    cache_date: Optional[date] = None,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Persist StockRawBundle to today's local JSON cache."""
    path = get_cache_path(ticker=bundle.ticker, cache_date=cache_date, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return path
