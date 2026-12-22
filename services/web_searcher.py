"""Stage 1 online information set (F_t) bilingual news retriever using Tavily API."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import settings
from models.schemas import MarketType, SourceTierType

logger = logging.getLogger(__name__)

MAX_SNIPPET_LENGTH = 500
DEFAULT_SEARCH_DAYS = 30
DEFAULT_MAX_RESULTS_PER_QUERY = 4

TIER1_INSTITUTIONAL_DOMAINS: Tuple[str, ...] = (
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "cnbc.com",
    "sec.gov",
    "barrons.com",
    "marketwatch.com",
    "cnyes.com",
    "money.udn.com",
    "ctee.com.tw",
    "mops.twse.com.tw",
    "twse.com.tw",
)

TIER2_FINANCIAL_MEDIA_DOMAINS: Tuple[str, ...] = (
    "yahoo.com",
    "forbes.com",
    "seekingalpha.com",
    "investing.com",
)

TIER2_OPINION_BLOG_DOMAINS: Tuple[str, ...] = (
    "investorplace.com",
    "fool.com",
    "zacks.com",
    "benzinga.com",
    "medium.com",
    "substack.com",
    "tipranks.com",
)


def classify_source_tier(url: str) -> SourceTierType:
    """Classify a news article URL into TIER1_INSTITUTIONAL, TIER2_FINANCIAL_MEDIA, TIER2_OPINION_BLOG, or UNKNOWN."""
    if not url:
        return "UNKNOWN"
    raw = str(url).strip()
    if not raw:
        return "UNKNOWN"
    if "://" not in raw:
        raw = f"https://{raw}"
    try:
        host = (urlparse(raw).hostname or "").lower()
    except ValueError:
        return "UNKNOWN"
    if not host:
        return "UNKNOWN"

    for domain in TIER1_INSTITUTIONAL_DOMAINS:
        if host == domain or host.endswith(f".{domain}"):
            return "TIER1_INSTITUTIONAL"
    for domain in TIER2_FINANCIAL_MEDIA_DOMAINS:
        if host == domain or host.endswith(f".{domain}"):
            return "TIER2_FINANCIAL_MEDIA"
    for domain in TIER2_OPINION_BLOG_DOMAINS:
        if host == domain or host.endswith(f".{domain}"):
            return "TIER2_OPINION_BLOG"
    return "UNKNOWN"


def _strip_tw_suffix(ticker: str) -> str:
    """Strip .TW or .TWO suffix to obtain the pure Taiwan stock code."""
    return re.sub(r"\.(TWO|TW)$", "", ticker.strip().upper())


def build_search_queries(ticker: str, name: str, market: MarketType) -> List[str]:
    """Construct localized financial search queries for TW or US markets."""
    clean_name = name.strip()
    if market == "TW":
        raw_code = _strip_tw_suffix(ticker)
        return [
            f"{clean_name} {raw_code} 財報 法說會 營收 展望".strip(),
            f"{clean_name} {raw_code} 目標價 訂單 風險".strip(),
        ]
    std_ticker = ticker.strip().upper()
    return [
        f"{std_ticker} {clean_name} earnings report guidance revenue growth".strip(),
        f"{std_ticker} {clean_name} analyst rating catalyst headwinds".strip(),
    ]


def _extract_date_str(published_date: Optional[str]) -> str:
    """Normalize published_date into YYYY-MM-DD if present."""
    if not published_date:
        return "UNKNOWN"
    match = re.search(r"\d{4}-\d{2}-\d{2}", str(published_date))
    if match:
        return match.group(0)
    return str(published_date)[:10]


def format_news_snippet(
    title: str,
    content: str,
    published_date: Optional[str] = None,
    max_length: Optional[int] = MAX_SNIPPET_LENGTH,
    source_tier: Optional[SourceTierType] = None,
) -> str:
    """Format a news item as '[YYYY-MM-DD] [SOURCE_TIER] title：content', optionally truncated to max_length."""
    date_str = _extract_date_str(published_date)
    clean_title = " ".join((title or "").split())
    clean_content = " ".join((content or "").split())
    tier_tag = f" [{source_tier}]" if source_tier else ""
    formatted = f"[{date_str}]{tier_tag} {clean_title}：{clean_content}"
    if max_length is None or max_length <= 0 or len(formatted) <= max_length:
        return formatted
    return formatted[: max_length - 3].rstrip() + "..."


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _execute_tavily_search(
    client: Any,
    query: str,
    days: int = DEFAULT_SEARCH_DAYS,
    max_results: int = DEFAULT_MAX_RESULTS_PER_QUERY,
) -> Dict[str, Any]:
    """Execute a single Tavily advanced news search with exponential backoff retry."""
    return client.search(
        query=query,
        search_depth="advanced",
        topic="news",
        days=days,
        max_results=max_results,
    )


def _create_tavily_client(api_key: Optional[str] = None) -> Any:
    """Create a TavilyClient instance lazily to keep imports lightweight."""
    key = api_key or settings.TAVILY_API_KEY
    if not key:
        raise ValueError("TAVILY_API_KEY is not configured in environment or .env.")
    from tavily import TavilyClient

    return TavilyClient(api_key=key)


def search_stock_news(
    ticker: str,
    name: str,
    market: MarketType,
    days: int = DEFAULT_SEARCH_DAYS,
    max_results_per_query: int = DEFAULT_MAX_RESULTS_PER_QUERY,
    api_key: Optional[str] = None,
    client: Any = None,
) -> List[str]:
    """Retrieve deduplicated recent financial news snippets (F_t) via Tavily."""
    tavily_client = client or _create_tavily_client(api_key=api_key)
    queries = build_search_queries(ticker=ticker, name=name, market=market)

    seen_urls: set[str] = set()
    snippets: List[str] = []

    for query in queries:
        response = _execute_tavily_search(
            client=tavily_client,
            query=query,
            days=days,
            max_results=max_results_per_query,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        for item in results:
            url = (item.get("url") or "").strip()
            if url:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
            snippet = format_news_snippet(
                title=item.get("title", ""),
                content=item.get("content", ""),
                published_date=item.get("published_date"),
                max_length=None,
                source_tier=classify_source_tier(url),
            )
            snippets.append(snippet)

    return snippets


async def search_stock_news_batch(
    targets: Sequence[Tuple[str, str, MarketType]],
    max_concurrency: int = 5,
    api_key: Optional[str] = None,
    client: Any = None,
) -> Dict[str, List[str]]:
    """Concurrently fetch news snippets for multiple tickers with asyncio.Semaphore(5)."""
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _worker(ticker: str, name: str, market: MarketType) -> Tuple[str, List[str]]:
        async with semaphore:
            snippets = await asyncio.to_thread(
                search_stock_news,
                ticker,
                name,
                market,
                DEFAULT_SEARCH_DAYS,
                DEFAULT_MAX_RESULTS_PER_QUERY,
                api_key,
                client,
            )
            return ticker, snippets

    results = await asyncio.gather(*(_worker(t, n, m) for t, n, m in targets))
    return dict(results)
