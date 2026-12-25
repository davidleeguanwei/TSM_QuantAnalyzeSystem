"""Unit tests for Stage 1 data ingestion services (tw_fetcher, us_fetcher, web_searcher)."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from models.exceptions import InsufficientDataError
from services import tw_fetcher, us_fetcher
from services.web_searcher import (
    MAX_SNIPPET_LENGTH,
    build_search_queries,
    search_stock_news,
    search_stock_news_batch,
)


def _make_ohlcv_df(
    n_days: int = 220,
    start_price: float = 100.0,
    daily_step: float = 0.2,
    zero_volume_indices: tuple[int, ...] = (),
    jump_index: int | None = None,
    jump_factor: float = 1.0,
) -> pd.DataFrame:
    """Create a deterministic mock OHLCV DataFrame matching yfinance history() output."""
    dates = pd.bdate_range(end=date.today(), periods=n_days)
    closes = []
    price = start_price
    for i in range(n_days):
        if i > 0:
            price += daily_step
        if jump_index is not None and i == jump_index:
            price = price * jump_factor
        closes.append(price)

    closes_arr = np.array(closes, dtype=float)
    volumes = np.full(n_days, 10_000, dtype=int)
    for idx in zero_volume_indices:
        volumes[idx] = 0

    return pd.DataFrame(
        {
            "Open": closes_arr * 0.995,
            "High": closes_arr * 1.01,
            "Low": closes_arr * 0.99,
            "Close": closes_arr,
            "Volume": volumes,
        },
        index=dates,
    )


def _mock_finmind_info_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"stock_id": "2330", "stock_name": "台積電", "type": "twse"},
            {"stock_id": "8069", "stock_name": "元太", "type": "tpex"},
        ]
    )


def test_tw_listed_and_otc_resolution(tmp_path):
    """Test TWSE (.TW) and TPEx (.TWO) auto-resolution, adjusted close, and Chinese names."""
    tw_fetcher._TW_STOCK_INFO_CACHE = None

    mock_df_2330 = _make_ohlcv_df(n_days=230, start_price=800.0, zero_volume_indices=(5, 10))
    mock_df_8069 = _make_ohlcv_df(n_days=225, start_price=220.0)

    def _fake_yf_ticker(symbol: str):
        mock_ticker = MagicMock()
        if symbol == "2330.TW":
            mock_ticker.history.return_value = mock_df_2330
        elif symbol == "8069.TWO":
            mock_ticker.history.return_value = mock_df_8069
        else:
            mock_ticker.history.return_value = pd.DataFrame()
        return mock_ticker

    with (
        patch.object(tw_fetcher, "_fetch_finmind_stock_info", return_value=_mock_finmind_info_df()),
        patch.object(tw_fetcher.yf, "Ticker", side_effect=_fake_yf_ticker) as mock_yf,
    ):
        bundle_twse = tw_fetcher.fetch_tw_stock("2330", fetch_news=False, cache_dir=tmp_path)
        bundle_tpex = tw_fetcher.fetch_tw_stock("8069", fetch_news=False, cache_dir=tmp_path)

        assert bundle_twse.ticker == "2330.TW"
        assert bundle_twse.market == "TW"
        assert "台積電" in bundle_twse.name
        assert len(bundle_twse.prices) == 228  # 230 minus 2 zero-volume rows

        assert bundle_tpex.ticker == "8069.TWO"
        assert bundle_tpex.market == "TW"
        assert "元太" in bundle_tpex.name
        assert len(bundle_tpex.prices) >= 200

        # Verify daily cache hit skips yfinance on second call
        call_count_before = mock_yf.call_count
        cached_bundle = tw_fetcher.fetch_tw_stock("2330", fetch_news=False, cache_dir=tmp_path)
        assert mock_yf.call_count == call_count_before
        assert cached_bundle.ticker == "2330.TW"
        assert len(cached_bundle.prices) == 228


def test_tw_abnormal_price_jump_logs_warning(tmp_path, caplog):
    """Single-day price change > 15% must emit a WARNING log for ex-dividend verification."""
    tw_fetcher._TW_STOCK_INFO_CACHE = None
    mock_df = _make_ohlcv_df(n_days=80, start_price=100.0, jump_index=40, jump_factor=0.80)

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = mock_df

    with (
        patch.object(tw_fetcher, "_fetch_finmind_stock_info", return_value=_mock_finmind_info_df()),
        patch.object(tw_fetcher.yf, "Ticker", return_value=mock_ticker),
        caplog.at_level(logging.WARNING),
    ):
        bundle = tw_fetcher.fetch_tw_stock("2330.TW", fetch_news=False, cache_dir=tmp_path)

    assert len(bundle.prices) == 80
    assert any("Abnormal single-day price move" in record.message for record in caplog.records)


def test_us_stock_standardization(tmp_path):
    """US stock fetcher returns market='US', English company name, and YYYY-MM-DD dates."""
    mock_df = _make_ohlcv_df(n_days=240, start_price=180.0, zero_volume_indices=(0,))

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = mock_df
    mock_ticker.info = {"shortName": "Apple Inc."}

    with patch.object(us_fetcher.yf, "Ticker", return_value=mock_ticker):
        bundle = us_fetcher.fetch_us_stock("aapl", fetch_news=False, cache_dir=tmp_path)

    assert bundle.ticker == "AAPL"
    assert bundle.market == "US"
    assert bundle.name == "Apple Inc."
    assert len(bundle.prices) == 239

    date_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    assert all(date_pattern.match(p.date) for p in bundle.prices)
    mock_ticker.history.assert_called_once_with(period="1y", auto_adjust=True)


def test_bilingual_news_search_and_deduplication():
    """Verify localized TW/US queries, Tavily params, URL deduplication, and 500-char truncation."""
    tw_queries = build_search_queries("2330.TW", "台積電", "TW")
    assert any("財報" in q and "2330" in q and "台積電" in q for q in tw_queries)

    us_queries = build_search_queries("NVDA", "NVIDIA Corporation", "US")
    assert any("earnings report" in q and "NVDA" in q for q in us_queries)

    long_content = "台積電法說會釋出強勁展望，AI 需求持續成長。" * 40
    mock_client_tw = MagicMock()
    mock_client_tw.search.side_effect = [
        {
            "results": [
                {
                    "url": "https://example.com/tw/1",
                    "title": "台積電法說會營收創新高",
                    "published_date": "2026-12-10T08:00:00Z",
                    "content": long_content,
                }
            ]
        },
        {
            "results": [
                {
                    "url": "https://example.com/tw/1",  # duplicate URL
                    "title": "台積電法說會營收創新高",
                    "published_date": "2026-12-10T08:00:00Z",
                    "content": long_content,
                },
                {
                    "url": "https://example.com/tw/2",
                    "title": "外資上調台積電目標價",
                    "published_date": "2026-12-11",
                    "content": "先進製程訂單滿載，毛利率表現優於預期。",
                },
            ]
        },
    ]

    tw_snippets = search_stock_news("2330.TW", "台積電", "TW", client=mock_client_tw)
    assert len(tw_snippets) == 2  # deduplicated
    assert all(len(s) <= MAX_SNIPPET_LENGTH for s in tw_snippets)
    assert any("台積電" in s and "營收" in s for s in tw_snippets)

    # Verify Tavily API call parameters
    first_call_kwargs = mock_client_tw.search.call_args_list[0].kwargs
    assert first_call_kwargs["search_depth"] == "advanced"
    assert first_call_kwargs["topic"] == "news"
    assert first_call_kwargs["days"] == 30
    assert first_call_kwargs["max_results"] == 4

    # US market English search
    mock_client_us = MagicMock()
    mock_client_us.search.side_effect = [
        {
            "results": [
                {
                    "url": "https://example.com/us/1",
                    "title": "NVIDIA beats earnings and raises guidance",
                    "published_date": "2026-12-09",
                    "content": "Data center revenue growth accelerated on strong Blackwell demand.",
                }
            ]
        },
        {
            "results": [
                {
                    "url": "https://example.com/us/2",
                    "title": "Analysts reiterate Buy rating on NVDA",
                    "published_date": "2026-12-12",
                    "content": "AI infrastructure spending remains a major catalyst.",
                }
            ]
        },
    ]
    us_snippets = search_stock_news("NVDA", "NVIDIA Corporation", "US", client=mock_client_us)
    assert len(us_snippets) == 2
    assert any("NVIDIA" in s and "earnings" in s for s in us_snippets)


@pytest.mark.asyncio
async def test_batch_news_search_asyncio():
    """Verify async batch news retrieval with Semaphore concurrency control."""
    mock_client = MagicMock()
    mock_client.search.return_value = {
        "results": [
            {
                "url": "https://example.com/batch/1",
                "title": "Quarterly update",
                "published_date": "2026-12-12",
                "content": "Strong revenue growth.",
            }
        ]
    }
    from models.schemas import MarketType
    targets: list[tuple[str, str, MarketType]] = [("NVDA", "NVIDIA", "US"), ("AAPL", "Apple", "US")]
    result = await search_stock_news_batch(targets, max_concurrency=5, client=mock_client)
    assert set(result.keys()) == {"NVDA", "AAPL"}
    assert len(result["NVDA"]) == 1
    assert len(result["AAPL"]) == 1


def test_invalid_ticker_raises_insufficient_data_error(tmp_path):
    """Non-existent ticker '999999' must gracefully raise InsufficientDataError."""
    tw_fetcher._TW_STOCK_INFO_CACHE = {}

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()

    with (
        patch.object(tw_fetcher.yf, "Ticker", return_value=mock_ticker),
        patch.object(tw_fetcher, "_fetch_finmind_adjusted_history", return_value=pd.DataFrame()),
    ):
        with pytest.raises(InsufficientDataError):
            tw_fetcher.fetch_tw_stock("999999", fetch_news=False, use_cache=False, cache_dir=tmp_path)
