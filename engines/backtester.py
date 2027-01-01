"""Zero-lookahead point-in-time historical backtesting engine (specs/05_BACKTEST_ENGINE.md)."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import settings
from engines.ai_evaluator import evaluate_and_build_report, is_fallback_evaluation
from engines.quant_filter import QuantConfig, evaluate_submartingale
from engines.strict_walk_forward_backtest import FrictionConfig
from models.exceptions import InsufficientDataError, InvalidPriceDataError
from models.schemas import (
    MarketType,
    NewsAuditItem,
    PillarScoreBreakdown,
    PointInTimeFundamentals,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
    VerdictType,
)
from services.cache import load_cached_bundle, save_cached_bundle
from services.fundamental_fetcher import (
    PreloadedYFTicker,
    compute_deterministic_composite_score,
    fetch_point_in_time_fundamentals,
    preload_yf_ticker_data,
)
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock
from services.web_searcher import (
    MAX_SNIPPET_LENGTH,
    _create_tavily_client,
    build_search_queries,
    classify_source_tier,
    format_news_snippet,
)

logger = logging.getLogger(__name__)

MIN_TRADING_DAYS = 60
DEFAULT_LOOKBACK_DAYS = 365
DEFAULT_HOLDING_DAYS = 21
DEFAULT_NEWS_LOOKBACK_DAYS = 30
DEFAULT_QUANT_THRESHOLD = 60.0
_ENTITY_SENTINEL = "\x00ENTITY_PLACEHOLDER\x00"

_EN_CORP_SUFFIX_RE = re.compile(
    r"(?:\b(?:and|&)\s+)?\b(?:corporation|corp\.?|incorporated|inc\.?|limited|ltd\.?|company|co\.?|holdings?|plc|n\.v\.|nv)\b\.?",
    flags=re.IGNORECASE,
)
_EN_GENERIC_NAME_WORDS: set[str] = {
    "and",
    "the",
    "for",
    "with",
    "group",
    "global",
    "worldwide",
    "international",
    "american",
    "united",
    "national",
    "taiwan",
    "china",
    "tech",
    "technology",
    "technologies",
    "systems",
    "motors",
    "energy",
    "bank",
    "banking",
    "financial",
    "capital",
    "partners",
    "semiconductor",
    "manufacturing",
    "wholesale",
    "pharma",
    "pharmaceutical",
    "pharmaceuticals",
    "therapeutics",
    "sciences",
    "biosciences",
    "health",
    "healthcare",
    "services",
    "solutions",
    "industries",
    "products",
    "communications",
    "networks",
    "software",
    "electronics",
    "micro",
    "devices",
    "labs",
    "laboratories",
    "retail",
    "stores",
    "foods",
    "brands",
    "ventures",
    "enterprises",
    "resources",
    "materials",
    "logistics",
    "media",
    "entertainment",
    "trust",
    "fund",
}
_ZH_CORP_SUFFIX_RE = re.compile(r"(?:股份有限公司|有限公司|控股公司|控股)$")

_ROC_YEAR_WITH_PREFIX_RE = re.compile(r"民國\s*(?:1\d{2}|[89]\d)\s*年?")
_ROC_YEAR_RE = re.compile(r"(?<!\d)(?:1\d{2}|[89]\d)\s*年")
_WESTERN_YEAR_RE = re.compile(r"(?<!\d)(?:19\d{2}|20\d{2})(?!\d)")

_ZH_LABELED_PRICE_RE = re.compile(
    r"(股價|收盤價|開盤價|目標價|均價|最新價|現價|盤中價|成交價|參考價|昨收|今開|收在|漲至|跌至|報價)"
    r"(?:\s*(?:為|來到|升至|跌破|突破|站上|約|達|至)?\s*)"
    r"(?:NT\$|US\$|TWD\s*|USD\s*|\$)?\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:元|塊|美元))?"
)
_CURRENCY_PRICE_RE = re.compile(
    r"(?:NT\$|US\$|USD\s+|TWD\s+|\$)\s*\d[\d,]*(?:\.\d+)?"
    r"(?![\d,]|\.\d|\s*(?:billion|million|trillion|bn|mn|[BMK]\b|億|萬|兆))"
    r"(?:\s*(?:元|美元))?",
    flags=re.IGNORECASE,
)


class BacktestConfig(BaseModel):
    """Configuration for zero-lookahead point-in-time historical backtesting."""

    tickers: List[str]
    market: MarketType
    evaluation_dates: List[str] = Field(
        ...,
        min_length=1,
        description="Historical evaluation dates T0 in YYYY-MM-DD format.",
    )
    holding_days: int = Field(default=DEFAULT_HOLDING_DAYS, ge=1)
    apply_friction: bool = Field(
        default=True,
        description="Whether to deduct realistic bilateral market friction (commission, tax, slippage).",
    )
    enable_ai_blind_test: bool = Field(default=True)
    use_fundamental_composite_gate: bool = Field(
        default=False,
        description="選配：啟用 0 額度綜合分數門檻（量化 50% + 基本面 P1/P3/P4 50%，完全無 AI 干涉）",
    )
    fundamental_composite_threshold: float = Field(
        default=65.0,
        ge=0.0,
        le=100.0,
        description="0 額度綜合分數門檻值（預設 65.0）",
    )
    lookback_days: int = Field(default=DEFAULT_LOOKBACK_DAYS, ge=MIN_TRADING_DAYS)
    history_years: int = Field(default=3, ge=1)
    quant_score_threshold: float = Field(default=DEFAULT_QUANT_THRESHOLD, ge=0.0, le=100.0)
    significance_level: float = Field(default=0.10, gt=0.0, lt=1.0)
    top_n_per_date: Optional[int] = Field(default=None, ge=1)


class HistoricalSliceResult(BaseModel):
    """Strict point-in-time price slice at T0 paired with realized out-of-sample T1 outcome."""

    eval_date: str
    anchor_date: str
    exit_date: str
    price_at_t0: float
    price_at_t1: float
    realized_log_return: float
    is_winner: bool
    bundle: StockRawBundle


class BacktestTradeRecord(BaseModel):
    """Single ticker evaluation record at historical checkpoint T0 with realized exit at T1."""

    eval_date: str
    exit_date: str
    ticker: str
    name: str = ""
    price_at_t0: float
    price_at_t1: float
    realized_log_return: float
    is_winner: bool
    quant_score: float
    is_statistically_submartingale: bool = False
    target_vol_weight: float = 0.0
    ewma_volatility: float = 0.0
    ai_verdict: Optional[VerdictType] = None
    ai_drift_score: Optional[int] = None
    final_composite_score: float
    news_count: int = 0
    news_snippets_preview: List[str] = Field(default_factory=list)
    news_audits: List[NewsAuditItem] = Field(default_factory=list)
    fundamentals: Optional[PointInTimeFundamentals] = None
    pillar_scores: Optional[PillarScoreBreakdown] = None
    ai_reasoning: str = ""


class PerDateBacktestSummary(BaseModel):
    """Aggregated backtest statistics for a single historical evaluation date T0."""

    eval_date: str
    total_signals: int
    overall_win_rate: float
    mean_realized_log_return: float
    quant_only_signals: int = 0
    quant_only_win_rate: float = 0.0
    quant_only_mean_log_return: float = 0.0
    hybrid_signals: int = 0
    hybrid_win_rate: float = 0.0
    hybrid_mean_log_return: float = 0.0
    broken_verdict_signals: int = 0
    broken_verdict_win_rate: float = 0.0
    broken_verdict_mean_log_return: float = 0.0


class BacktestSummaryReport(BaseModel):
    """Summary backtest report including Quant-Only vs Quant+AI ablation metrics."""

    total_signals: int
    overall_win_rate: float
    mean_realized_log_return: float
    strong_verdict_win_rate: float
    broken_verdict_win_rate: float
    quant_only_signals: int = 0
    quant_only_win_rate: float = 0.0
    quant_only_mean_log_return: float = 0.0
    hybrid_signals: int = 0
    hybrid_win_rate: float = 0.0
    hybrid_mean_log_return: float = 0.0
    strong_verdict_signals: int = 0
    strong_verdict_mean_log_return: float = 0.0
    broken_verdict_signals: int = 0
    broken_verdict_mean_log_return: float = 0.0
    records: List[BacktestTradeRecord] = Field(default_factory=list)
    per_date_summary: List[PerDateBacktestSummary] = Field(default_factory=list)


def _dedupe_and_sort_prices(prices: Sequence[PricePoint]) -> List[PricePoint]:
    """Return PricePoints sorted strictly ascending by YYYY-MM-DD with duplicates removed."""
    by_date: Dict[str, PricePoint] = {}
    for point in prices:
        by_date[point.date] = point
    return [by_date[d] for d in sorted(by_date.keys())]


def slice_historical_bundle(
    full_bundle: StockRawBundle,
    eval_date: str,
    holding_days: int = DEFAULT_HOLDING_DAYS,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    min_trading_days: int = MIN_TRADING_DAYS,
    reference_today: Optional[date] = None,
    apply_friction: bool = False,
) -> Optional[HistoricalSliceResult]:
    """Strictly slice historical prices at T0 with zero lookahead and resolve exit price at T1.

    - Input window for Stage 2 quant engine is strictly constrained to [T0 - lookback_days, T0].
    - Exit T1 is the `holding_days`-th trading day strictly after T0.
    - Returns None if history before T0 has fewer than `min_trading_days` rows or T1 has not arrived.
    """
    t0_date = date.fromisoformat(eval_date)
    today = reference_today or date.today()
    sorted_prices = _dedupe_and_sort_prices(full_bundle.prices)

    past_prices = [p for p in sorted_prices if p.date <= eval_date]
    future_prices = [p for p in sorted_prices if p.date > eval_date]

    window_start_str = (t0_date - timedelta(days=lookback_days)).isoformat()
    window_prices = [p for p in past_prices if p.date >= window_start_str]

    if len(window_prices) < min_trading_days:
        logger.debug(
            "Skipping %s at %s: only %d trading days in lookback window (need %d).",
            full_bundle.ticker,
            eval_date,
            len(window_prices),
            min_trading_days,
        )
        return None

    if len(future_prices) < holding_days:
        logger.debug(
            "Skipping %s at %s: only %d future trading days available (need %d).",
            full_bundle.ticker,
            eval_date,
            len(future_prices),
            holding_days,
        )
        return None

    anchor_point = window_prices[-1]
    exit_point = future_prices[holding_days - 1]
    exit_dt = date.fromisoformat(exit_point.date)

    if exit_dt > today:
        logger.debug(
            "Skipping %s at %s: exit date %s is after reference today %s.",
            full_bundle.ticker,
            eval_date,
            exit_point.date,
            today.isoformat(),
        )
        return None

    if anchor_point.close <= 0.0 or exit_point.close <= 0.0:
        logger.warning(
            "Skipping %s at %s: non-positive anchor/exit close price (%.4f -> %.4f).",
            full_bundle.ticker,
            eval_date,
            anchor_point.close,
            exit_point.close,
        )
        return None

    if apply_friction:
        friction = FrictionConfig.for_market(full_bundle.market, "STOCK")
        eff_entry = float(anchor_point.close) * (1.0 + friction.entry_cost_rate)
        eff_exit = float(exit_point.close) * (1.0 - friction.exit_cost_rate)
    else:
        eff_entry = float(anchor_point.close)
        eff_exit = float(exit_point.close)

    realized_log_return = float(np.log(max(eff_exit, 1e-12) / max(eff_entry, 1e-12)))
    is_winner = bool(eff_exit > eff_entry)

    # Strict anti-lookahead bundle: never leak future prices, live news, or future fetched_at
    sliced_bundle = StockRawBundle(
        ticker=full_bundle.ticker,
        name=full_bundle.name,
        market=full_bundle.market,
        prices=window_prices,
        news_snippets=[],
        fetched_at=datetime(t0_date.year, t0_date.month, t0_date.day),
    )

    if max(p.date for p in sliced_bundle.prices) > eval_date:
        raise RuntimeError(f"Look-ahead bias guard triggered for {full_bundle.ticker} at {eval_date}!")

    return HistoricalSliceResult(
        eval_date=eval_date,
        anchor_date=anchor_point.date,
        exit_date=exit_point.date,
        price_at_t0=float(anchor_point.close),
        price_at_t1=float(exit_point.close),
        realized_log_return=realized_log_return,
        is_winner=is_winner,
        bundle=sliced_bundle,
    )


# Bilingual aliases & ADR tickers for common TW/US stocks where yfinance only provides English/truncated names
COMMON_ENTITY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "2330": ("台積電", "台灣積體電路", "TSMC", "TSM"),
    "2317": ("鴻海", "鴻海精密", "Foxconn", "Hon Hai"),
    "2454": ("聯發科", "MediaTek"),
    "2308": ("台達電", "台達電子", "Delta Electronics"),
    "2382": ("廣達", "廣達電腦", "Quanta"),
    "2881": ("富邦金", "富邦金控", "Fubon"),
    "2882": ("國泰金", "國泰金控", "Cathay Financial"),
    "2891": ("中信金", "中信金控", "CTBC"),
    "2303": ("聯電", "聯華電子", "UMC"),
    "3711": ("日月光", "日月光投控", "ASE", "ASX"),
    "2412": ("中華電", "中華電信", "Chunghwa Telecom", "CHT"),
    "1216": ("統一", "統一企業", "Uni-President"),
    "2886": ("兆豐金", "兆豐金控", "Mega Financial"),
    "3231": ("緯創", "緯創資通", "Wistron"),
    "2357": ("華碩", "華碩電腦", "ASUS", "ASUSTeK"),
    "3008": ("大立光", "大立光電", "Largan"),
    "2379": ("瑞昱", "瑞昱半導體", "Realtek"),
    "3034": ("聯詠", "聯詠科技", "Novatek"),
    "2603": ("長榮", "長榮海運", "Evergreen Marine"),
    "8069": ("元太", "元太科技", "E Ink"),
    "NVDA": ("輝達", "英偉達", "Nvidia"),
    "AAPL": ("蘋果", "Apple"),
    "MSFT": ("微軟", "Microsoft"),
    "GOOGL": ("谷歌", "Alphabet", "Google"),
    "GOOG": ("谷歌", "Alphabet", "Google"),
    "META": ("臉書", "Facebook", "Meta"),
    "AMZN": ("亞馬遜", "Amazon"),
    "TSLA": ("特斯拉", "Tesla"),
    "AMD": ("超微", "Advanced Micro Devices"),
    "INTC": ("英特爾", "Intel"),
    "AVGO": ("博通", "Broadcom"),
    "MU": ("美光", "Micron"),
    "ASML": ("艾司摩爾", "阿斯麥"),
    "KLAC": ("科磊", "KLA"),
    "LRCX": ("科林研發", "泛林", "Lam Research"),
    "PLTR": ("帕蘭泰爾", "Palantir"),
    "WMT": ("沃爾瑪", "Walmart"),
}


def _get_builtin_aliases(ticker: str) -> List[str]:
    """Return known bilingual aliases and ADR symbols for a ticker (case-insensitive)."""
    cleaned = ticker.strip().upper()
    if not cleaned:
        return []
    stripped = re.sub(r"\.(TWO|TW)$", "", cleaned, flags=re.IGNORECASE)
    aliases: List[str] = []
    for key in (cleaned, stripped):
        if key in COMMON_ENTITY_ALIASES:
            aliases.extend(COMMON_ENTITY_ALIASES[key])
    return list(dict.fromkeys(aliases))


def _discover_contextual_aliases(text: str, ticker_variants: Sequence[str]) -> List[str]:
    """Auto-discover adjacent CJK/English company names and secondary ADR tickers paired with known tickers."""
    if not text or not ticker_variants:
        return []
    ticker_group = "|".join(_build_token_pattern(v) for v in ticker_variants)
    discovered: List[str] = []

    # Pattern 1: CJK company short name directly preceding ticker, e.g. "台積電(2330-TW)" or "台積電2330"
    cjk_before_ticker = re.compile(
        rf"([\u4e00-\u9fff]{{2,6}})\s*(?:[（(]\s*(?:(?:TWSE|TPEx|TPE)\s*[:：]\s*)?)?(?:{ticker_group})(?:\s*[-–]\s*(?:TW|TWO))?",
        flags=re.IGNORECASE,
    )
    for m in cjk_before_ticker.finditer(text):
        cand = m.group(1).strip()
        if cand and not any(sw in cand for sw in ("營收", "速報", "公告", "新聞", "今日", "今天", "台股", "股價")):
            discovered.append(cand)

    # Pattern 2: English acronym/name before parenthesized exchange ticker, e.g. "TSMC (TWSE: 2330; NYSE: TSM)"
    en_before_paren = re.compile(
        rf"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9&.-]{{1,15}})\s*[（(]\s*(?:TWSE|TPEx|NYSE|NASDAQ|TPE)\s*[:：]\s*(?:{ticker_group})(?:[^)）]*)[)）]",
        flags=re.IGNORECASE,
    )
    for m in en_before_paren.finditer(text):
        cand = m.group(1).strip()
        if len(cand) >= 2 and cand.lower() not in _EN_GENERIC_NAME_WORDS:
            discovered.append(cand)

    # Pattern 3: Secondary cross-listed ticker in same parenthesis, e.g. "(TWSE: 2330; NYSE: TSM)"
    cross_listed = re.compile(
        rf"[（(][^()（）]*(?:{ticker_group})[^()（）]*[;；,，]\s*(?:NYSE|NASDAQ|TWSE|TPEx|TPE)\s*[:：]\s*([A-Z0-9.-]{{2,10}})\s*[)）]",
        flags=re.IGNORECASE,
    )
    for m in cross_listed.finditer(text):
        discovered.append(m.group(1).strip())

    return list(dict.fromkeys(discovered))


def _extract_ticker_variants(ticker: str) -> List[str]:
    """Extract full ticker, hyphenated TW code (2330-TW), and raw Taiwan code (longest first)."""
    cleaned = ticker.strip()
    if not cleaned:
        return []
    variants = [cleaned]
    m_tw = re.match(r"^(.+?)\.(TWO|TW)$", cleaned, flags=re.IGNORECASE)
    if m_tw:
        raw_code, suffix = m_tw.group(1), m_tw.group(2).upper()
        variants.append(f"{raw_code}-{suffix}")
        variants.append(raw_code)
    # Deduplicate case-insensitively while preserving longest first
    unique: Dict[str, str] = {}
    for v in variants:
        if v:
            unique[v.upper()] = v
    return sorted(unique.values(), key=len, reverse=True)


def _extract_name_variants(
    name: str,
    extra_names: Optional[Sequence[str]] = None,
) -> List[str]:
    """Dynamically extract full names, suffix-stripped names, and core brand stems (Longest-First)."""
    raw_names: List[str] = []
    if name:
        raw_names.append(name)
    if extra_names:
        raw_names.extend(n for n in extra_names if n)

    candidates: List[str] = []
    for raw in raw_names:
        cleaned = " ".join(str(raw).split()).strip()
        if not cleaned:
            continue
        candidates.append(cleaned)

        zh_short = _ZH_CORP_SUFFIX_RE.sub("", cleaned).strip()
        if zh_short and len(zh_short) >= 2:
            candidates.append(zh_short)

        en_short = _EN_CORP_SUFFIX_RE.sub("", cleaned).strip(" ,.-&")
        en_short = re.sub(r"(?:\s+(?:and|&))+$", "", en_short, flags=re.IGNORECASE).strip(" ,.-&")
        en_short = " ".join(en_short.split())
        if en_short and len(en_short) >= 2:
            candidates.append(en_short)

            # Extract all distinctive brand/surname stems from ASCII names (excluding generic stopwords)
            if en_short.isascii():
                words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", en_short)
                for token in words:
                    if len(token) >= 4 and token.lower() not in _EN_GENERIC_NAME_WORDS:
                        candidates.append(token)

    unique: Dict[str, str] = {}
    for c in candidates:
        if len(c) >= 2:
            unique[c.lower()] = c
    return sorted(unique.values(), key=len, reverse=True)


def _build_token_pattern(token: str) -> str:
    """Build a boundary-safe regex pattern for an ASCII or CJK entity token."""
    escaped = re.escape(token)
    if token.isascii():
        return rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
    return escaped


def anonymize_text(
    text: str,
    ticker: str,
    name: str,
    alias: str = "ASSET_X",
    mask_prices: bool = True,
    extra_names: Optional[Sequence[str]] = None,
) -> str:
    """Mask company names (longest-first with optional corporate suffixes), tickers, years, and prices.

    Example:
        anonymize_text("台積電 (2330) 在 2025 年營收大增", ticker="2330.TW", name="台積電")
        -> "目標公司 (ASSET_X) 在 [YEAR] 年營收大增"
    """
    if not text:
        return text

    masked = text
    ticker_variants = _extract_ticker_variants(ticker)
    # Merge explicit extra_names + built-in bilingual aliases + contextually discovered aliases
    merged_extra: List[str] = list(extra_names or [])
    merged_extra.extend(_get_builtin_aliases(ticker))
    merged_extra.extend(_discover_contextual_aliases(masked, ticker_variants))
    # Strictly sorted Longest-First so full names like "Eli Lilly and Company" match before "Eli Lilly"/"Lilly"
    name_variants = _extract_name_variants(name, extra_names=merged_extra)

    optional_corp_suffix = (
        r"(?:\s*(?:(?:and|&)\s+)?(?:corporation|corp\.?|incorporated|inc\.?|limited|ltd\.?|"
        r"company|co\.?|holdings?|plc|n\.v\.|nv)\b\.?)?"
    )
    name_group = "|".join(_build_token_pattern(v) for v in name_variants)
    name_with_suffix_group = f"(?:{name_group}){optional_corp_suffix}" if name_group else ""
    ticker_group = "|".join(_build_token_pattern(v) for v in ticker_variants)
    optional_cross_exchange = r"(?:\s*[;；,，]\s*(?:TWSE|TPEx|NYSE|NASDAQ|TPE)\s*[:：]\s*[A-Za-z0-9.-]{1,10})*"

    # 1a. Mask combined "Company Name [Corp Suffix] (TICKER)" and "TICKER (Company Name [Corp Suffix])" first
    if name_with_suffix_group and ticker_group:
        combined_name_ticker = re.compile(
            rf"(?:{name_with_suffix_group})\s*[（(]\s*(?:(?:TWSE|TPEx|NYSE|NASDAQ|TPE)\s*[:：]\s*)?(?:{ticker_group}){optional_cross_exchange}\s*[）)]",
            flags=re.IGNORECASE,
        )
        masked = combined_name_ticker.sub(_ENTITY_SENTINEL, masked)

        combined_ticker_name = re.compile(
            rf"(?:{ticker_group})\s*[（(]\s*(?:{name_with_suffix_group})\s*[）)]",
            flags=re.IGNORECASE,
        )
        masked = combined_ticker_name.sub(_ENTITY_SENTINEL, masked)

    # 1b. Mask standalone company names (Longest-First + optional corporate suffix) BEFORE bare tickers
    if name_with_suffix_group:
        masked = re.sub(name_with_suffix_group, _ENTITY_SENTINEL, masked, flags=re.IGNORECASE)

    # 1c. Mask standalone parenthesized tickers such as "(2330)", "(2330-TW)", or "(TWSE: 2330; NYSE: TSM)"
    if ticker_group:
        paren_ticker = re.compile(
            rf"[（(]\s*(?:(?:TWSE|TPEx|NYSE|NASDAQ|TPE)\s*[:：]\s*)?(?:{ticker_group}){optional_cross_exchange}\s*[）)]",
            flags=re.IGNORECASE,
        )
        masked = paren_ticker.sub(_ENTITY_SENTINEL, masked)

    # 1d. Mask standalone tickers / raw codes
    if ticker_group:
        masked = re.sub(ticker_group, _ENTITY_SENTINEL, masked, flags=re.IGNORECASE)

    # Collapse any adjacent duplicate sentinels (e.g. "目標公司 (ASSET_X) 目標公司 (ASSET_X)")
    masked = re.sub(rf"{re.escape(_ENTITY_SENTINEL)}(?:\s*{re.escape(_ENTITY_SENTINEL)})+", _ENTITY_SENTINEL, masked)

    # Replace temporary sentinel with canonical blinded entity label
    masked = masked.replace(_ENTITY_SENTINEL, f"目標公司 ({alias})")

    # 2. Mask ROC years (e.g. 民國114年, 113年) and Western years (e.g. 2024, 2025)
    masked = _ROC_YEAR_WITH_PREFIX_RE.sub("[YEAR]", masked)
    masked = _ROC_YEAR_RE.sub("[YEAR]", masked)
    masked = _WESTERN_YEAR_RE.sub("[YEAR]", masked)

    # 3. Mask explicit absolute stock prices (without touching revenue growth percentages/billions)
    if mask_prices:
        masked = _ZH_LABELED_PRICE_RE.sub(r"\1 [PRICE]", masked)
        masked = _CURRENCY_PRICE_RE.sub("[PRICE]", masked)

    return masked


def assert_no_entity_leakage(
    text: str,
    ticker: str,
    name: str,
    extra_names: Optional[Sequence[str]] = None,
    check_years: bool = False,
) -> None:
    """Runtime anti-leakage scanner: raise ValueError if any ticker, core name stem, or year leaks."""
    if not text:
        return

    leaked: List[str] = []
    merged_extra = list(extra_names or []) + _get_builtin_aliases(ticker)
    tokens = _extract_name_variants(name, extra_names=merged_extra) + _extract_ticker_variants(ticker)
    for token in tokens:
        pattern = _build_token_pattern(token)
        if re.search(pattern, text, flags=re.IGNORECASE):
            leaked.append(token)

    if check_years and _WESTERN_YEAR_RE.search(text):
        leaked.extend(_WESTERN_YEAR_RE.findall(text))

    if leaked:
        unique_leaked = list(dict.fromkeys(leaked))
        raise ValueError(
            f"Blind backtest entity leakage detected for {ticker}: residual tokens {unique_leaked}"
        )


_EN_MONTH_MAP: Dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_URL_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])(?!\d)")
_TEXT_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])(?!\d)")
_TEXT_EN_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(\d{1,2}),?\s+(20\d{2})\b",
    flags=re.IGNORECASE,
)
_TEXT_ZH_DATE_RE = re.compile(r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def _extract_dates_from_text(text: str) -> List[date]:
    """Extract all valid calendar dates (ISO, English Month DD YYYY, or Chinese YYYY年M月D日)."""
    if not text:
        return []
    found: List[date] = []
    for y, m, d in _TEXT_ISO_DATE_RE.findall(text):
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    for month_str, d, y in _TEXT_EN_DATE_RE.findall(text):
        month_num = _EN_MONTH_MAP.get(month_str.lower())
        if month_num:
            try:
                found.append(date(int(y), month_num, int(d)))
            except ValueError:
                continue
    for y, m, d in _TEXT_ZH_DATE_RE.findall(text):
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    return found


def _resolve_item_published_date(
    item: Dict[str, Any],
    window_start_date: date,
    t0_date: date,
) -> Optional[date]:
    """Resolve publication date from published_date, URL, or article text with zero-lookahead guard.

    Tavily `topic="general"` frequently omits `published_date` even when bounded by
    `start_date`/`end_date`. When `published_date` is absent, we fall back to explicit dates
    in the URL or title/content while strictly rejecting any article mentioning dates > T0.
    """
    explicit = _parse_published_date(item.get("published_date"))
    if explicit is not None:
        return explicit

    # Fallback 1: explicit date embedded in URL path (e.g. /2024/05/31/...)
    url = str(item.get("url") or "")
    url_match = _URL_DATE_RE.search(url)
    if url_match:
        try:
            return date(int(url_match.group(1)), int(url_match.group(2)), int(url_match.group(3)))
        except ValueError:
            pass

    # Fallback 2: explicit dates in title/content (reject if ANY date > t0_date)
    combined_text = f"{item.get('title', '')}\n{item.get('content', '')}"
    text_dates = _extract_dates_from_text(combined_text)
    if any(dt > t0_date for dt in text_dates):
        return max(text_dates)  # Will be rejected by pub_date > t0_date guardrail
    in_window = [dt for dt in text_dates if window_start_date <= dt <= t0_date]
    if in_window:
        return max(in_window)

    # Strict zero-lookahead guardrail: never blindly stamp undated articles with t0_date.
    # Undated articles must be dropped to prevent evergreen/updated pages from leaking post-T0 info.
    return None


def _parse_published_date(published_date: Optional[str]) -> Optional[date]:
    """Strictly parse Tavily published_date string into a date object; return None on failure."""
    if not published_date:
        return None
    raw = str(published_date).strip()
    if not raw:
        return None

    iso_match = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", raw)
    if iso_match:
        try:
            return date(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            )
        except ValueError:
            return None

    try:
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            return dt.date()
    except (TypeError, ValueError):
        return None

    return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=8),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _execute_historical_tavily_search(
    client: Any,
    query: str,
    start_date: str,
    end_date: str,
    max_results: int = 4,
) -> Dict[str, Any]:
    """Execute a date-bounded Tavily search strictly within [start_date, end_date]."""
    return client.search(
        query=query,
        search_depth="advanced",
        topic="general",
        start_date=start_date,
        end_date=end_date,
        max_results=max_results,
    )


def fetch_historical_blind_news(
    ticker: str,
    name: str,
    market: MarketType,
    eval_date: str,
    alias: str = "ASSET_X",
    lookback_days: int = DEFAULT_NEWS_LOOKBACK_DAYS,
    max_results_per_query: int = 4,
    api_key: Optional[str] = None,
    client: Any = None,
) -> List[str]:
    """Fetch [T0 - 30d, T0] news via Tavily, drop any undated or > T0 articles, and anonymize text."""
    t0_date = date.fromisoformat(eval_date)
    window_start_date = t0_date - timedelta(days=lookback_days)
    start_date_str = window_start_date.strftime("%Y-%m-%d")
    end_date_str = t0_date.strftime("%Y-%m-%d")

    tavily_client = client or _create_tavily_client(api_key=api_key)
    queries = build_search_queries(ticker=ticker, name=name, market=market)

    seen_urls: set[str] = set()
    blind_snippets: List[str] = []

    for query in queries:
        response = _execute_historical_tavily_search(
            client=tavily_client,
            query=query,
            start_date=start_date_str,
            end_date=end_date_str,
            max_results=max_results_per_query,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        for item in results:
            pub_date = _resolve_item_published_date(
                item,
                window_start_date=window_start_date,
                t0_date=t0_date,
            )
            # Hard timestamp guardrail: reject unparseable, future (> T0), or out-of-window articles
            if pub_date is None or pub_date > t0_date or pub_date < window_start_date:
                continue

            url = (item.get("url") or "").strip()
            if url:
                if url in seen_urls:
                    continue
                seen_urls.add(url)

            raw_snippet = format_news_snippet(
                title=item.get("title", ""),
                content=item.get("content", ""),
                published_date=pub_date.isoformat(),
                max_length=None,
                source_tier=classify_source_tier(url),
            )
            blind_snippet = anonymize_text(
                raw_snippet,
                ticker=ticker,
                name=name,
                alias=alias,
                mask_prices=True,
            )
            blind_snippets.append(blind_snippet)

    return blind_snippets


def _compute_group_stats(records: Sequence[BacktestTradeRecord]) -> tuple[int, float, float]:
    """Return (count, win_rate, mean_realized_log_return) for a subset of trade records."""
    count = len(records)
    if count == 0:
        return 0, 0.0, 0.0
    win_rate = float(sum(1 for r in records if r.is_winner) / count)
    mean_ret = float(np.mean([r.realized_log_return for r in records]))
    return count, win_rate, mean_ret


def summarize_backtest_records(
    records: Sequence[BacktestTradeRecord],
    quant_score_threshold: float = DEFAULT_QUANT_THRESHOLD,
) -> BacktestSummaryReport:
    """Aggregate BacktestTradeRecords into overall, per-date, and ablation comparison statistics."""
    record_list = list(records)

    total_signals, overall_win_rate, mean_realized_log_return = _compute_group_stats(record_list)

    quant_only = [
        r
        for r in record_list
        if r.is_statistically_submartingale and r.quant_score >= quant_score_threshold
    ]
    q_count, q_win, q_ret = _compute_group_stats(quant_only)

    hybrid = [
        r
        for r in record_list
        if r.is_statistically_submartingale
        and (r.ai_verdict is not None or bool(r.ai_reasoning))
        and r.final_composite_score >= quant_score_threshold
        and r.ai_verdict != "BROKEN"
    ]
    h_count, h_win, h_ret = _compute_group_stats(hybrid)

    strong = [r for r in record_list if r.ai_verdict == "STRONG"]
    s_count, s_win, s_ret = _compute_group_stats(strong)

    broken = [r for r in record_list if r.ai_verdict == "BROKEN"]
    b_count, b_win, b_ret = _compute_group_stats(broken)

    # Group per evaluation date T0
    by_date: Dict[str, List[BacktestTradeRecord]] = {}
    for rec in record_list:
        by_date.setdefault(rec.eval_date, []).append(rec)

    per_date_summary: List[PerDateBacktestSummary] = []
    for eval_date in sorted(by_date.keys()):
        date_recs = by_date[eval_date]
        d_total, d_win, d_ret = _compute_group_stats(date_recs)
        dq_cnt, dq_win, dq_ret = _compute_group_stats(
            [
                r
                for r in date_recs
                if r.is_statistically_submartingale and r.quant_score >= quant_score_threshold
            ]
        )
        dh_cnt, dh_win, dh_ret = _compute_group_stats(
            [
                r
                for r in date_recs
                if r.is_statistically_submartingale
                and (r.ai_verdict is not None or bool(r.ai_reasoning))
                and r.final_composite_score >= quant_score_threshold
                and r.ai_verdict != "BROKEN"
            ]
        )
        db_cnt, db_win, db_ret = _compute_group_stats(
            [r for r in date_recs if r.ai_verdict == "BROKEN"]
        )
        per_date_summary.append(
            PerDateBacktestSummary(
                eval_date=eval_date,
                total_signals=d_total,
                overall_win_rate=d_win,
                mean_realized_log_return=d_ret,
                quant_only_signals=dq_cnt,
                quant_only_win_rate=dq_win,
                quant_only_mean_log_return=dq_ret,
                hybrid_signals=dh_cnt,
                hybrid_win_rate=dh_win,
                hybrid_mean_log_return=dh_ret,
                broken_verdict_signals=db_cnt,
                broken_verdict_win_rate=db_win,
                broken_verdict_mean_log_return=db_ret,
            )
        )

    return BacktestSummaryReport(
        total_signals=total_signals,
        overall_win_rate=overall_win_rate,
        mean_realized_log_return=mean_realized_log_return,
        strong_verdict_win_rate=s_win,
        broken_verdict_win_rate=b_win,
        quant_only_signals=q_count,
        quant_only_win_rate=q_win,
        quant_only_mean_log_return=q_ret,
        hybrid_signals=h_count,
        hybrid_win_rate=h_win,
        hybrid_mean_log_return=h_ret,
        strong_verdict_signals=s_count,
        strong_verdict_mean_log_return=s_ret,
        broken_verdict_signals=b_count,
        broken_verdict_mean_log_return=b_ret,
        records=record_list,
        per_date_summary=per_date_summary,
    )


def _fetch_full_history_bundle(
    ticker: str,
    market: MarketType,
    required_lookback_days: int,
    earliest_needed_date: str,
    cache_dir: Path,
) -> StockRawBundle:
    """Fetch multi-year adjusted price history once per ticker with dedicated backtest cache."""
    cached = load_cached_bundle(ticker, cache_dir=cache_dir)
    if cached is not None and cached.prices:
        earliest_cached = min(p.date for p in cached.prices)
        if earliest_cached <= earliest_needed_date:
            return cached

    fetcher = fetch_tw_stock if market == "TW" else fetch_us_stock
    bundle = fetcher(
        ticker=ticker,
        lookback_days=required_lookback_days,
        fetch_news=False,
        use_cache=False,
        cache_dir=cache_dir,
    )
    save_cached_bundle(bundle, cache_dir=cache_dir)
    return bundle


async def run_backtest_async(
    config: BacktestConfig,
    historical_bundles: Optional[Dict[str, StockRawBundle]] = None,
    tavily_client: Any = None,
    cache_dir: Optional[Path] = None,
    reference_today: Optional[date] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> BacktestSummaryReport:
    """Execute zero-lookahead point-in-time historical backtest across all evaluation dates."""

    def _report_progress(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, pct)), msg)

    if not config.tickers or not config.evaluation_dates:
        _report_progress(1.0, "無有效回測標的或切點。")
        return summarize_backtest_records([], quant_score_threshold=config.quant_score_threshold)

    today = reference_today or date.today()
    sorted_eval_dates = sorted(set(config.evaluation_dates))
    earliest_t0 = date.fromisoformat(sorted_eval_dates[0])
    earliest_needed_date = (earliest_t0 - timedelta(days=config.lookback_days)).isoformat()
    required_lookback_days = max(
        config.history_years * 365,
        (today - earliest_t0).days + config.lookback_days + 30,
    )
    bt_cache_dir = cache_dir or (settings.CACHE_DIR / "backtest_history")

    # Step 1: Load or fetch multi-year full adjusted history once per ticker
    bundles_by_ticker: Dict[str, StockRawBundle] = {}
    if historical_bundles is not None:
        for ticker in config.tickers:
            bundle = historical_bundles.get(ticker)
            if bundle is None:
                # Try case-insensitive match or stripped TW code fallback
                for key, val in historical_bundles.items():
                    if key.upper() == ticker.upper() or val.ticker.upper() == ticker.upper():
                        bundle = val
                        break
            if bundle is not None:
                bundles_by_ticker[bundle.ticker] = bundle
    else:
        total_tickers = len(config.tickers)
        _report_progress(0.05, f"下載 {total_tickers} 檔 {config.market} 歷史還原權息資料（本地快取復用）...")
        for idx, ticker in enumerate(config.tickers, start=1):
            try:
                bundle = await asyncio.to_thread(
                    _fetch_full_history_bundle,
                    ticker,
                    config.market,
                    required_lookback_days,
                    earliest_needed_date,
                    bt_cache_dir,
                )
                bundles_by_ticker[bundle.ticker] = bundle
            except (InsufficientDataError, InvalidPriceDataError) as exc:
                logger.warning("Skipping %s in backtest history fetch: %s", ticker, exc)
            except Exception as exc:
                logger.warning("Failed to fetch full history for %s: %s", ticker, exc)
            _report_progress(
                0.05 + 0.30 * (idx / total_tickers),
                f"已載入歷史行情 {idx}/{total_tickers} ({ticker})",
            )

    if not bundles_by_ticker:
        _report_progress(1.0, "無法取得有效歷史股價資料，回測結束。")
        return summarize_backtest_records([], quant_score_threshold=config.quant_score_threshold)

    # Step 2: Walk-forward evaluation at each historical cutoff T0
    quant_cfg = QuantConfig(significance_level=config.significance_level)
    all_records: List[BacktestTradeRecord] = []
    total_dates = len(sorted_eval_dates)
    bt_yf_cache: Dict[str, PreloadedYFTicker] = {}

    for d_idx, eval_date in enumerate(sorted_eval_dates, start=1):
        base_pct = 0.35 + 0.60 * ((d_idx - 1) / total_dates)
        _report_progress(
            base_pct,
            f"執行歷史切點 T0={eval_date} ({d_idx}/{total_dates}) 時間切片與量化檢定...",
        )

        # Slice strictly at T0 and run Stage 2 quant_filter
        sliced_items: List[tuple[HistoricalSliceResult, Any]] = []
        for bundle in bundles_by_ticker.values():
            slice_res = slice_historical_bundle(
                full_bundle=bundle,
                eval_date=eval_date,
                holding_days=config.holding_days,
                lookback_days=config.lookback_days,
                reference_today=today,
                apply_friction=config.apply_friction,
            )
            if slice_res is None:
                continue

            try:
                quant_res = evaluate_submartingale(slice_res.bundle, config=quant_cfg)
            except InvalidPriceDataError as exc:
                logger.warning("Quant check skipped for %s at %s: %s", bundle.ticker, eval_date, exc)
                continue

            sliced_items.append((slice_res, quant_res))

        # Sort descending by quant_score so top candidates are prioritized for blind AI testing
        sliced_items.sort(key=lambda pair: pair[1].quant_score, reverse=True)

        # Determine which candidates undergo blind AI evaluation (to avoid wasting API quota)
        ai_candidate_tickers: set[str] = set()
        if config.enable_ai_blind_test:
            qualifying = [
                pair[1].ticker
                for pair in sliced_items
                if pair[1].is_statistically_submartingale
                and pair[1].quant_score >= config.quant_score_threshold
            ]
            if config.top_n_per_date is not None:
                qualifying = qualifying[: config.top_n_per_date]
            ai_candidate_tickers = set(qualifying)

        alias_counter = 0
        for slice_res, quant_res in sliced_items:
            ai_verdict: Optional[VerdictType] = None
            ai_drift_score: Optional[int] = None
            final_composite_score = float(quant_res.quant_score)
            news_count = 0
            news_snippets_preview: List[str] = []
            news_audits: List[NewsAuditItem] = []
            pit_fundamentals: Optional[PointInTimeFundamentals] = None
            pillar_scores: Optional[PillarScoreBreakdown] = None
            ai_reasoning = ""

            if config.use_fundamental_composite_gate and not config.enable_ai_blind_test and quant_res.is_statistically_submartingale and quant_res.quant_score >= config.quant_score_threshold:
                t_key = slice_res.bundle.ticker
                if slice_res.bundle.market == "TW" and t_key not in bt_yf_cache:
                    bt_yf_cache[t_key] = await asyncio.to_thread(preload_yf_ticker_data, t_key)
                try:
                    pit_fundamentals = await asyncio.to_thread(
                        fetch_point_in_time_fundamentals,
                        t_key,
                        slice_res.bundle.market,
                        eval_date,
                        slice_res.bundle.prices,
                        bt_yf_cache.get(t_key),
                    )
                except Exception:
                    pit_fundamentals = None
                comp_res = compute_deterministic_composite_score(
                    quant_score=quant_res.quant_score,
                    fundamentals=pit_fundamentals,
                    threshold=config.fundamental_composite_threshold,
                )
                final_composite_score = comp_res.composite_score
                pillar_scores = PillarScoreBreakdown(
                    fundamental_quality_score=comp_res.p1_fundamental,
                    expectation_news_score=None,
                    valuation_margin_score=comp_res.p3_valuation,
                    crowding_extension_score=comp_res.p4_crowding,
                    weighted_ai_score=comp_res.fundamental_score,
                )
                f_str = f"{comp_res.fundamental_score:.1f}" if comp_res.fundamental_score is not None else "N/A(沿用量化分)"
                ai_reasoning = (
                    f"0 額度綜合分數（無 AI）：量化 {comp_res.quant_score:.1f} × 50% + "
                    f"基本面 P1/P3/P4 {f_str} × 50% = {comp_res.composite_score:.1f}"
                    f"（{'通過' if comp_res.passed_threshold else '未達'} >= {comp_res.threshold:.0f}）"
                )
            elif config.enable_ai_blind_test and quant_res.ticker in ai_candidate_tickers:
                alias_counter += 1
                alias = f"ASSET_{alias_counter:02d}"
                _report_progress(
                    base_pct + 0.60 * (0.5 / total_dates),
                    f"T0={eval_date} 盲測基本面體檢與 AI 評估 {alias} (對應標的已遮罩)...",
                )
                try:
                    pit_fundamentals = await asyncio.to_thread(
                        fetch_point_in_time_fundamentals,
                        slice_res.bundle.ticker,
                        slice_res.bundle.market,
                        eval_date,
                        slice_res.bundle.prices,
                    )
                except Exception as exc:
                    logger.warning(
                        "Point-in-time fundamentals fetch failed for %s at %s: %s",
                        slice_res.bundle.ticker,
                        eval_date,
                        exc,
                    )
                    pit_fundamentals = None

                try:
                    blind_news = await asyncio.to_thread(
                        fetch_historical_blind_news,
                        slice_res.bundle.ticker,
                        slice_res.bundle.name,
                        slice_res.bundle.market,
                        eval_date,
                        alias,
                        DEFAULT_NEWS_LOOKBACK_DAYS,
                        4,
                        None,
                        tavily_client,
                    )
                except Exception as exc:
                    logger.warning(
                        "Historical blind news failed for %s at %s; continuing with empty F_t: %s",
                        slice_res.bundle.ticker,
                        eval_date,
                        exc,
                    )
                    blind_news = []

                news_count = len(blind_news)
                news_snippets_preview = list(blind_news)

                if news_count == 0:
                    # No-news neutral guardrail: skip LLM to avoid blind-guessing WEAK penalty
                    ai_verdict = None
                    ai_drift_score = None
                    final_composite_score = float(quant_res.quant_score)
                    ai_reasoning = (
                        f"無新聞（中性維持量化分數）：歷史切點 {eval_date} 前 "
                        f"{DEFAULT_NEWS_LOOKBACK_DAYS} 天內無有效公開新聞，跳過 AI 評分以免誤判為 WEAK。"
                    )
                else:
                    # Re-sanitize all blind news snippets and enforce runtime zero-leakage guard before LLM
                    sanitized_news = [
                        anonymize_text(
                            s,
                            ticker=slice_res.bundle.ticker,
                            name=slice_res.bundle.name,
                            alias=alias,
                            mask_prices=True,
                        )
                        for s in blind_news
                    ]
                    for s in sanitized_news:
                        assert_no_entity_leakage(
                            s,
                            ticker=slice_res.bundle.ticker,
                            name=slice_res.bundle.name,
                            check_years=True,
                        )
                    news_snippets_preview = sanitized_news

                    # De-identify absolute FCF dollar amount before passing into blind AI prompt
                    blind_fundamentals = (
                        pit_fundamentals.model_copy(update={"free_cash_flow_ttm": None})
                        if pit_fundamentals is not None
                        else None
                    )
                    blind_bundle = slice_res.bundle.model_copy(
                        update={
                            "ticker": alias,
                            "name": f"目標公司 ({alias})",
                            "news_snippets": sanitized_news,
                            "fundamentals": blind_fundamentals,
                        }
                    )
                    blind_quant = quant_res.model_copy(update={"ticker": alias})

                    final_report = await evaluate_and_build_report(
                        bundle=blind_bundle,
                        quant=blind_quant,
                    )
                    # Pass all NewsAuditItem titles & extracted facts through the same anonymizer
                    news_audits = [
                        audit.model_copy(
                            update={
                                "title": anonymize_text(
                                    audit.title,
                                    ticker=slice_res.bundle.ticker,
                                    name=slice_res.bundle.name,
                                    alias=alias,
                                    mask_prices=True,
                                ),
                                "extracted_facts": [
                                    anonymize_text(
                                        f,
                                        ticker=slice_res.bundle.ticker,
                                        name=slice_res.bundle.name,
                                        alias=alias,
                                        mask_prices=True,
                                    )
                                    for f in audit.extracted_facts
                                ],
                            }
                        )
                        for audit in final_report.ai_eval.news_audits
                    ]
                    pillar_scores = final_report.ai_eval.pillar_scores
                    if is_fallback_evaluation(final_report.ai_eval):
                        # Fallback guardrail: preserve pure quant_score and do not label as WEAK
                        ai_verdict = None
                        ai_drift_score = None
                        final_composite_score = float(quant_res.quant_score)
                        ai_reasoning = final_report.ai_eval.reasoning_summary
                    else:
                        ai_verdict = final_report.ai_eval.submartingale_verdict
                        ai_drift_score = final_report.ai_eval.drift_continuation_score
                        final_composite_score = final_report.final_composite_score
                        ai_reasoning = final_report.ai_eval.reasoning_summary

            all_records.append(
                BacktestTradeRecord(
                    eval_date=eval_date,
                    exit_date=slice_res.exit_date,
                    ticker=slice_res.bundle.ticker,
                    name=slice_res.bundle.name,
                    price_at_t0=slice_res.price_at_t0,
                    price_at_t1=slice_res.price_at_t1,
                    realized_log_return=slice_res.realized_log_return,
                    is_winner=slice_res.is_winner,
                    quant_score=quant_res.quant_score,
                    is_statistically_submartingale=quant_res.is_statistically_submartingale,
                    target_vol_weight=float(quant_res.target_vol_weight or 0.0),
                    ewma_volatility=float(
                        quant_res.ewma_volatility
                        if quant_res.ewma_volatility is not None
                        else quant_res.annualized_volatility
                    ),
                    ai_verdict=ai_verdict,
                    ai_drift_score=ai_drift_score,
                    final_composite_score=final_composite_score,
                    news_count=news_count,
                    news_snippets_preview=news_snippets_preview,
                    news_audits=news_audits,
                    fundamentals=pit_fundamentals,
                    pillar_scores=pillar_scores,
                    ai_reasoning=ai_reasoning,
                )
            )

    report = summarize_backtest_records(
        all_records,
        quant_score_threshold=config.quant_score_threshold,
    )
    _report_progress(1.0, f"回測完成！共評估 {report.total_signals} 筆歷史切點樣本。")
    return report


def run_backtest(
    config: BacktestConfig,
    historical_bundles: Optional[Dict[str, StockRawBundle]] = None,
    tavily_client: Any = None,
    cache_dir: Optional[Path] = None,
    reference_today: Optional[date] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> BacktestSummaryReport:
    """Synchronous entry point wrapping run_backtest_async."""
    return asyncio.run(
        run_backtest_async(
            config=config,
            historical_bundles=historical_bundles,
            tavily_client=tavily_client,
            cache_dir=cache_dir,
            reference_today=reference_today,
            progress_callback=progress_callback,
        )
    )


def format_backtest_summary_table(report: BacktestSummaryReport) -> str:
    """Render a clean CLI comparison table for Quant-Only vs Quant+AI Filter ablation results."""
    lines = [
        "=" * 78,
        "Submartingale 零前視偏差歷史回測對照表 (Point-in-Time Backtest Report)",
        "=" * 78,
        f"{'分組 (Group)':<32} | {'樣本數':>6} | {'勝率 (Win%)':>11} | {'平均對數報酬':>12}",
        "-" * 78,
        f"{'全市場樣本 (All Evaluated)':<30} | {report.total_signals:>6d} | "
        f"{report.overall_win_rate:>10.2%} | {report.mean_realized_log_return:>+11.2%}",
        f"{'純量化基準組 (Quant-Only >=60)':<28} | {report.quant_only_signals:>6d} | "
        f"{report.quant_only_win_rate:>10.2%} | {report.quant_only_mean_log_return:>+11.2%}",
        f"{'量化+AI 混合組 (Quant + AI)':<29} | {report.hybrid_signals:>6d} | "
        f"{report.hybrid_win_rate:>10.2%} | {report.hybrid_mean_log_return:>+11.2%}",
        f"{'AI 判定 STRONG 子集合':<29} | {report.strong_verdict_signals:>6d} | "
        f"{report.strong_verdict_win_rate:>10.2%} | {report.strong_verdict_mean_log_return:>+11.2%}",
        f"{'AI 判定 BROKEN 避險攔截組':<27} | {report.broken_verdict_signals:>6d} | "
        f"{report.broken_verdict_win_rate:>10.2%} | {report.broken_verdict_mean_log_return:>+11.2%}",
        "=" * 78,
    ]
    if report.per_date_summary:
        lines.append("各歷史切點 (T0) 表現明細：")
        lines.append(
            f"{'切點 T0':<12} | {'樣本':>4} | {'整體勝率':>8} | {'量化組勝率':>10} | "
            f"{'混合組勝率':>10} | {'BROKEN數':>8} | {'平均報酬':>9}"
        )
        lines.append("-" * 78)
        for item in report.per_date_summary:
            lines.append(
                f"{item.eval_date:<12} | {item.total_signals:>4d} | "
                f"{item.overall_win_rate:>7.1%} | {item.quant_only_win_rate:>9.1%} | "
                f"{item.hybrid_win_rate:>9.1%} | {item.broken_verdict_signals:>8d} | "
                f"{item.mean_realized_log_return:>+8.2%}"
            )
        lines.append("=" * 78)
    return "\n".join(lines)


def compute_checkpoint_portfolio_analytics(
    records: Sequence[BacktestTradeRecord],
    quant_score_threshold: float = DEFAULT_QUANT_THRESHOLD,
    holding_days: int = DEFAULT_HOLDING_DAYS,
    market: MarketType = "TW",
    sizing_mode: str = "equal_weight",
    regime_multipliers_by_date: Optional[Dict[str, float]] = None,
    max_single_weight: float = 1.0,
    target_annual_vol: float = 0.13,
    composite_score_threshold: float = 65.0,
    idle_cash_sweep: bool = True,
    use_composite_gate: bool = False,
) -> Dict[str, Any]:
    """Compute multi-checkpoint cumulative equity curves, dynamic exposures, Sharpe, MDD, Payoff, PF & IR.

    Benchmark is always 'all' (equal-weight across all evaluated stocks at each checkpoint T0).
    For filtered strategies (7-Gate, Quant-Only, Quant+AI):
      - ``sizing_mode="equal_weight"``: 100% equal-weight across qualifying stocks (pure stock-picking test).
      - ``sizing_mode="vol_regime"``: real-account sizing matching Tab 1/2 — uses each qualifying stock's
        ``target_vol_weight`` capped by the cutoff's market regime ``risk_multiplier`` (BULL 100% /
        SIDEWAYS 50% / BEAR 0%), with unallocated cash earning 0%.
    """
    record_list = list(records)
    if not record_list:
        return {"dates": [], "raw_dates": [], "strategies": []}

    by_date: Dict[str, List[BacktestTradeRecord]] = {}
    for rec in record_list:
        by_date.setdefault(rec.eval_date, []).append(rec)

    raw_dates = sorted(by_date.keys())
    num_dates = len(raw_dates)
    dates_with_start = ["起點 (1.0x)", *raw_dates]

    periods_per_year = 252.0 / max(1.0, float(holding_days))
    rf_annual = 0.015 if market == "TW" else 0.040
    rf_per_period = rf_annual / periods_per_year

    has_zero_quota_composite = bool(use_composite_gate) or any(
        r.ai_reasoning.startswith("0 額度綜合分數") for r in record_list
    )
    has_ai_eval = (not has_zero_quota_composite) and any(
        r.ai_verdict is not None or bool(r.ai_reasoning) for r in record_list
    )

    strategy_specs: List[tuple[str, str, str, str, Callable[[BacktestTradeRecord], bool]]] = [
        (
            "all",
            "全市場樣本 (基準 Benchmark)",
            "#64748b",
            "dash",
            lambda r: True,
        ),
        (
            "seven_gate",
            "純 7 大關通過組 (不卡分數)",
            "#f59e0b",
            "solid",
            lambda r: bool(r.is_statistically_submartingale),
        ),
        (
            "quant_only",
            f"純量化基準組 (過 7 大關且 >= {quant_score_threshold:.0f})",
            "#2563eb",
            "solid",
            lambda r: bool(r.is_statistically_submartingale) and r.quant_score >= quant_score_threshold,
        ),
    ]
    if has_zero_quota_composite:
        strategy_specs.append(
            (
                "composite_no_ai",
                f"綜合分數組 (無 AI，過 7 大關且 >= {composite_score_threshold:.0f})",
                "#10b981",
                "solid",
                lambda r: bool(r.is_statistically_submartingale)
                and r.quant_score >= quant_score_threshold
                and r.final_composite_score >= composite_score_threshold,
            )
        )
    elif has_ai_eval:
        strategy_specs.append(
            (
                "hybrid",
                "量化＋AI 混合組 (Quant + AI Filter)",
                "#10b981",
                "solid",
                lambda r: bool(r.is_statistically_submartingale)
                and (r.ai_verdict is not None or bool(r.ai_reasoning))
                and r.final_composite_score >= quant_score_threshold
                and r.ai_verdict != "BROKEN",
            )
        )

    def _compute_mdd(equity_series: Sequence[float]) -> float:
        arr = np.asarray(equity_series, dtype=float)
        if arr.size == 0:
            return 0.0
        peaks = np.maximum.accumulate(arr)
        drawdowns = arr / np.where(peaks > 0.0, peaks, 1.0) - 1.0
        return float(np.min(drawdowns))

    computed: List[Dict[str, Any]] = []
    sweep_entries_by_key: Dict[str, List[Dict[str, Any]]] = {}
    sweep_sym_lbl = "💵 00864B (短債停泊)" if market == "TW" else "💵 SGOV (短債停泊)"
    sweep_name_lbl = "中信美國公債0-1年 (閒置資金停泊)" if market == "TW" else "iShares 0-3M 美國國庫券 (閒置資金停泊)"
    from services.rf_rate_provider import get_pit_risk_free_rate
    bm_period_returns: Optional[np.ndarray] = None
    bm_cum_return: float = 0.0
    bm_cagr: float = 0.0
    bm_sharpe: Optional[float] = None
    bm_mdd: float = 0.0
    bm_calmar: Optional[float] = None

    total_years = num_dates / periods_per_year

    for key, label, color, dash, pred in strategy_specs:
        period_returns: List[float] = []
        exposures: List[float] = []
        capital_exposures: List[float] = []
        counts: List[int] = []
        equity_curve: List[float] = [1.0]
        matched_trades: List[BacktestTradeRecord] = []

        eq = 1.0
        for d in raw_dates:
            day_all = by_date[d]
            total_n = len(day_all)
            day_sel = [r for r in day_all if pred(r)]
            sel_n = len(day_sel)
            matched_trades.extend(day_sel)
            counts.append(sel_n)
            exposures.append(float(sel_n / total_n) if total_n > 0 else 0.0)

            if key == "all":
                cap_exp = 1.0 if total_n > 0 else 0.0
                if sel_n > 0:
                    simple_rets = [float(np.exp(r.realized_log_return) - 1.0) for r in day_sel]
                    p_ret = float(np.mean(simple_rets))
                else:
                    p_ret = 0.0
            elif sel_n > 0:
                budget_cap = (
                    max(0.0, min(1.0, float(regime_multipliers_by_date.get(d, 1.0))))
                    if (sizing_mode == "vol_regime" and regime_multipliers_by_date is not None)
                    else 1.0
                )
                cap_single = max(0.01, min(1.0, float(max_single_weight)))
                raw_weights = []
                for r in day_sel:
                    ewma_v = float(getattr(r, "ewma_volatility", 0.0) or 0.0)
                    if ewma_v > 1e-6:
                        raw_weights.append(min(cap_single, float(target_annual_vol) / ewma_v))
                    else:
                        saved_w = max(0.0, float(getattr(r, "target_vol_weight", 0.0) or 0.0))
                        raw_weights.append(min(cap_single, saved_w) if saved_w > 1e-12 else 0.0)
                raw_sum = sum(raw_weights)
                if raw_sum <= 1e-12:
                    raw_weights = [min(cap_single, 1.0 / sel_n) for _ in day_sel]
                    raw_sum = sum(raw_weights)
                scale = (budget_cap / raw_sum) if (raw_sum > budget_cap and raw_sum > 1e-12) else 1.0
                eff_weights = [w * scale for w in raw_weights]
                cap_exp = min(1.0, float(sum(eff_weights)))

                simple_rets = [float(np.exp(r.realized_log_return) - 1.0) for r in day_sel]
                if sizing_mode == "vol_regime":
                    p_ret = float(sum(w * sr for w, sr in zip(eff_weights, simple_rets)))
                else:
                    p_ret = float(np.mean(simple_rets))
            else:
                cap_exp = 0.0
                p_ret = 0.0
            if idle_cash_sweep and key != "all" and sizing_mode == "vol_regime":
                idle_w_cp = max(0.0, 1.0 - cap_exp)
                is_bear_cp = bool(regime_multipliers_by_date is not None and regime_multipliers_by_date.get(d, 1.0) <= 1e-6)
                if idle_w_cp > 1e-6 and (len(day_sel) >= 2 or is_bear_cp):
                    # Park idle cash in short-term T-bill ETF using Point-in-Time historical Rf minus 0.10% spread
                    pit_rf_ann = get_pit_risk_free_rate(d, market, allow_network=True)
                    sweep_net_period = max(0.0, (pit_rf_ann / periods_per_year) - 0.001)
                    p_ret += idle_w_cp * sweep_net_period
                    day_exit = day_all[0].exit_date if day_all else d
                    trigger_lbl = "BEAR 空頭避險" if is_bear_cp else f"持股 {len(day_sel)} 檔餘額停泊"
                    sweep_entries_by_key.setdefault(key, []).append(
                        {
                            "eval_date": d,
                            "exit_date": day_exit,
                            "ticker": sweep_sym_lbl,
                            "name": sweep_name_lbl,
                            "idle_weight": round(float(idle_w_cp), 4),
                            "rf_annual": round(float(pit_rf_ann), 5),
                            "net_return": round(float(sweep_net_period), 5),
                            "log_return": round(float(np.log(max(1e-9, 1.0 + sweep_net_period))), 5),
                            "reason": (
                                f"{trigger_lbl}｜停泊比例 {idle_w_cp:.1%}｜"
                                f"當時動態年率 {pit_rf_ann:.2%}（扣 0.10% 調度價差，單期淨息 {sweep_net_period:+.2%}）"
                            ),
                        }
                    )
            capital_exposures.append(cap_exp)
            period_returns.append(p_ret)
            eq *= max(1e-6, 1.0 + p_ret)
            equity_curve.append(round(eq, 6))

        p_arr = np.asarray(period_returns, dtype=float)
        cum_return = float(equity_curve[-1] - 1.0)
        eq_arr = np.asarray(equity_curve, dtype=float)
        run_max = np.maximum.accumulate(eq_arr)
        mdd = float(np.min((eq_arr - run_max) / np.where(run_max > 0.0, run_max, 1.0))) if len(eq_arr) > 0 else 0.0
        cagr = float(equity_curve[-1] ** (1.0 / total_years) - 1.0) if (total_years > 0.0 and equity_curve[-1] > 0.0) else 0.0

        sharpe: Optional[float] = None
        if num_dates >= 2 and len(matched_trades) > 0:
            rf_vec = np.asarray(
                [get_pit_risk_free_rate(d_i, market, allow_network=True) / periods_per_year for d_i in raw_dates],
                dtype=float,
            )
            ex_arr = p_arr - rf_vec
            std_ex = float(np.std(ex_arr, ddof=1))
            if std_ex * np.sqrt(periods_per_year) > 0.005:
                sharpe = float((float(np.mean(ex_arr)) / std_ex) * np.sqrt(periods_per_year))

        calmar_ratio: Optional[float] = None
        if len(matched_trades) > 0:
            abs_mdd = abs(mdd)
            if abs_mdd > 1e-12:
                calmar_ratio = float(cagr / abs_mdd)
            elif cagr > 1e-12:
                calmar_ratio = float("inf")
            else:
                calmar_ratio = 0.0

        # Trade-level win rate, payoff ratio & profit factor (simple return basis)
        total_trades = len(matched_trades)
        if total_trades > 0:
            trade_simple = [float(np.exp(r.realized_log_return) - 1.0) for r in matched_trades]
            wins = [x for x in trade_simple if x > 0.0]
            losses = [x for x in trade_simple if x <= 0.0]
            win_rate = float(len(wins) / total_trades)
            if wins and losses:
                avg_win = float(np.mean(wins))
                avg_loss_abs = abs(float(np.mean(losses)))
                payoff_ratio: Optional[float] = avg_win / avg_loss_abs if avg_loss_abs > 1e-12 else float("inf")
                sum_loss_abs = abs(float(np.sum(losses)))
                profit_factor: Optional[float] = float(np.sum(wins)) / sum_loss_abs if sum_loss_abs > 1e-12 else float("inf")
            elif wins and not losses:
                payoff_ratio = float("inf")
                profit_factor = float("inf")
            else:
                payoff_ratio = 0.0
                profit_factor = 0.0
        else:
            win_rate = 0.0
            payoff_ratio = None
            profit_factor = None

        avg_exposure = float(np.mean(exposures)) if exposures else 0.0
        avg_capital_exposure = float(np.mean(capital_exposures)) if capital_exposures else 0.0
        avg_idle_cash = max(0.0, 1.0 - avg_capital_exposure)
        cash_checkpoints = int(sum(1 for c in counts if c == 0))

        if key == "all":
            bm_period_returns = p_arr
            bm_cum_return = cum_return
            bm_cagr = cagr
            bm_sharpe = sharpe
            bm_mdd = mdd
            bm_calmar = calmar_ratio
            excess_cum_return: Optional[float] = 0.0
            cagr_vs_bm: float = 0.0
            sharpe_vs_bm: Optional[float] = 0.0 if sharpe is not None else None
            mdd_vs_bm: Optional[float] = 0.0
            calmar_vs_bm: Optional[float] = 0.0 if (calmar_ratio is not None and np.isfinite(calmar_ratio)) else None
            beat_bm_rate: Optional[float] = None
            info_ratio: Optional[float] = None
        else:
            excess_cum_return = cum_return - bm_cum_return
            cagr_vs_bm = cagr - bm_cagr
            sharpe_vs_bm = (sharpe - bm_sharpe) if (sharpe is not None and bm_sharpe is not None) else None
            mdd_vs_bm = mdd - bm_mdd
            calmar_vs_bm = (
                (calmar_ratio - bm_calmar)
                if (
                    calmar_ratio is not None
                    and bm_calmar is not None
                    and np.isfinite(calmar_ratio)
                    and np.isfinite(bm_calmar)
                )
                else None
            )
            assert bm_period_returns is not None
            diff_arr = p_arr - bm_period_returns
            beat_bm_rate = float(np.mean(diff_arr > 1e-12))
            info_ratio = None
            if num_dates >= 2:
                te = float(np.std(diff_arr, ddof=1))
                if te > 1e-12:
                    info_ratio = float((float(np.mean(diff_arr)) / te) * np.sqrt(periods_per_year))

        computed.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "dash": dash,
                "equity_curve": equity_curve,
                "period_returns": period_returns,
                "exposures": exposures,
                "capital_exposures": capital_exposures,
                "counts": counts,
                "total_trades": total_trades,
                "cumulative_return": cum_return,
                "cagr": cagr,
                "cagr_vs_benchmark": cagr_vs_bm,
                "excess_cumulative_return": excess_cum_return,
                "sharpe": sharpe,
                "sharpe_vs_benchmark": sharpe_vs_bm,
                "mdd": mdd,
                "mdd_vs_benchmark": mdd_vs_bm,
                "calmar_ratio": calmar_ratio,
                "calmar_vs_benchmark": calmar_vs_bm,
                "win_rate": win_rate,
                "payoff_ratio": payoff_ratio,
                "profit_factor": profit_factor,
                "avg_exposure": avg_exposure,
                "avg_capital_exposure": avg_capital_exposure,
                "avg_idle_cash": avg_idle_cash,
                "cash_checkpoints": cash_checkpoints,
                "num_checkpoints": num_dates,
                "beat_benchmark_rate": beat_bm_rate,
                "information_ratio": info_ratio,
            }
        )

    return {
        "dates": dates_with_start,
        "raw_dates": raw_dates,
        "strategies": computed,
        "sweep_entries_by_key": sweep_entries_by_key,
    }


def simulate_intra_period_daily_entries(
    tickers: Sequence[str],
    market: MarketType,
    evaluation_dates: Sequence[str],
    holding_days: int = DEFAULT_HOLDING_DAYS,
    max_single_weight: float = 0.25,
    quant_score_threshold: float = DEFAULT_QUANT_THRESHOLD,
    significance_level: float = 0.10,
    use_regime_filter: bool = True,
    use_composite_gate: bool = False,
    composite_score_threshold: float = 65.0,
    idle_cash_sweep: bool = True,
    lookback_days: int = 252,
    historical_bundles: Optional[Dict[str, StockRawBundle]] = None,
    benchmark_bundle: Optional[StockRawBundle] = None,
    cache_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Simulate Tab-1-style daily staggered entries inside each [T0, T0+H] checkpoint window.

    Within each period [T0, T1]:
    - Starts with 100% fresh period cash budget (capped daily by market regime if enabled).
    - Scans all not-yet-invested watchlist tickers on EVERY trading day t in [T0, T1) using
      strictly historical prices <= t (zero look-ahead).
    - Newly qualified tickers (ordered by quant_score desc) are allocated
      ``min(avail_budget, min(max_single_weight, 0.15 / ewma_vol))`` and held until T1.
    - Tickers already invested in this period are never duplicated; signals arriving after
      the period budget is exhausted are skipped and counted.
    """
    from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, classify_market_regime

    def _report_progress(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, float(pct))), msg)

    eval_dates = sorted(set(evaluation_dates))
    if not tickers or not eval_dates:
        _report_progress(1.0, "無有效回測標的或切點。")
        return {"dates": [], "raw_dates": [], "strategies": [], "entries": []}

    bt_cache = cache_dir or (settings.CACHE_DIR / "backtest_history")
    wf_cache = settings.CACHE_DIR / "strict_wf_history"

    # 1. Load historical bundles (reuse existing cache; zero network if already run in Tab 5)
    bundles: Dict[str, StockRawBundle] = {}
    earliest_t0 = date.fromisoformat(eval_dates[0])
    req_days = max(lookback_days + 365, (date.today() - earliest_t0).days + lookback_days + 60)
    earliest_needed_str = (earliest_t0 - timedelta(days=int(lookback_days * 1.55) + 30)).isoformat()
    if historical_bundles is not None:
        bundles = dict(historical_bundles)
    else:
        total_t = max(1, len(tickers))
        for t_idx, sym in enumerate(tickers, start=1):
            _report_progress(
                0.02 + 0.08 * (t_idx / total_t),
                f"載入歷史股價資料 ({t_idx}/{total_t} 檔)：{sym}",
            )
            raw_s = str(sym).strip().upper()
            norm = f"{raw_s}.TW" if (market == "TW" and "." not in raw_s) else raw_s
            loaded = None
            for cdir in (bt_cache, wf_cache, settings.CACHE_DIR):
                b = load_cached_bundle(norm, cache_dir=cdir)
                if b is not None and len(b.prices) >= 120:
                    earliest_cached = min(p.date for p in b.prices)
                    if earliest_cached <= earliest_needed_str:
                        loaded = b
                        break
            if loaded is None:
                try:
                    loaded = _fetch_full_history_bundle(
                        norm, market, req_days, earliest_needed_str, cache_dir=bt_cache
                    )
                except Exception:
                    continue
            bundles[loaded.ticker] = loaded

    if not bundles:
        return {"dates": [], "raw_dates": [], "strategies": [], "entries": []}

    # 2. Load benchmark for regime filter & trading calendar
    bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[market]
    bm_bnd = benchmark_bundle
    if bm_bnd is None:
        for cdir in (wf_cache, bt_cache, settings.CACHE_DIR):
            b = load_cached_bundle(bm_ticker, cache_dir=cdir)
            if b is not None and len(b.prices) >= 200:
                earliest_bm_cached = min(p.date for p in b.prices)
                if earliest_bm_cached <= earliest_needed_str:
                    bm_bnd = b
                    break
        if bm_bnd is None:
            try:
                bm_bnd = _fetch_full_history_bundle(
                    bm_ticker, market, req_days, earliest_needed_str, cache_dir=wf_cache
                )
            except Exception:
                bm_bnd = None

    # Build fast per-ticker date->index maps
    price_maps: Dict[str, Dict[str, float]] = {}
    sorted_prices: Dict[str, List[PricePoint]] = {}
    all_cal_dates_set = set()
    for t_sym, bnd in bundles.items():
        pts = sorted(bnd.prices, key=lambda p: p.date)
        sorted_prices[t_sym] = pts
        price_maps[t_sym] = {p.date: float(p.close) for p in pts}
        for p in pts:
            all_cal_dates_set.add(p.date)

    if bm_bnd is not None and bm_bnd.prices:
        bm_pts_sorted = sorted(bm_bnd.prices, key=lambda p: p.date)
        cal_dates = [p.date for p in bm_pts_sorted]
    else:
        bm_pts_sorted = []
        cal_dates = sorted(all_cal_dates_set)

    if not cal_dates:
        return {"dates": [], "raw_dates": [], "strategies": [], "entries": []}

    # Pre-compute friction & quant config
    friction = FrictionConfig.for_market(market, "STOCK")
    cap_single = max(0.05, min(1.0, float(max_single_weight)))
    q_cfg = QuantConfig(
        asset_mode="STOCK",
        significance_level=significance_level,
        max_single_weight=cap_single,
        enforce_liquidity_guard=True,
        enforce_fdr=False,
    )

    # Pre-cache daily regime multiplier for dates encountered
    regime_cache: Dict[str, tuple[float, str]] = {}

    def _get_regime_at(d_str: str) -> tuple[float, str]:
        if not use_regime_filter or not bm_pts_sorted:
            return 1.0, "BULL"
        if d_str not in regime_cache:
            past_bm = [p for p in bm_pts_sorted if p.date <= d_str]
            st_r = classify_market_regime(
                past_bm, market=market, benchmark_ticker=bm_ticker, as_of_date=d_str
            )
            regime_cache[d_str] = (float(st_r.risk_multiplier), str(st_r.regime))
        return regime_cache[d_str]

    # Cache per-(ticker, date) quant evaluation so all strategies share exact computation
    eval_cache: Dict[tuple[str, str], Optional[QuantCheckResult]] = {}
    comp_cache: Dict[tuple[str, str], float] = {}
    sec_facts_cache: Dict[str, Optional[dict]] = {}
    yf_preload_cache: Dict[str, PreloadedYFTicker] = {}
    if use_composite_gate:
        total_b = max(1, len(bundles))
        if market == "US":
            from services.fundamental_fetcher import _fetch_sec_company_facts

            _sec_dir = settings.CACHE_DIR / "sec_edgar_wf"
            for b_idx, t_sym in enumerate(bundles.keys(), start=1):
                _report_progress(
                    0.10 + 0.10 * (b_idx / total_b),
                    f"預載 SEC EDGAR 歷史財報快照 ({b_idx}/{total_b} 檔)：{t_sym}",
                )
                try:
                    sec_facts_cache[t_sym] = _fetch_sec_company_facts(t_sym, cache_dir=_sec_dir)
                except Exception:
                    sec_facts_cache[t_sym] = None
        else:
            # Preload TW yfinance quarterly statements ONCE per ticker (turns 1,600 HTTP calls into ~8!)
            for b_idx, t_sym in enumerate(bundles.keys(), start=1):
                _report_progress(
                    0.10 + 0.10 * (b_idx / total_b),
                    f"預載台股季財報與本益比快照 ({b_idx}/{total_b} 檔)：{t_sym}",
                )
                yf_preload_cache[t_sym] = preload_yf_ticker_data(t_sym)

    def _get_composite_on_date(t_sym: str, d_str: str, q_res: QuantCheckResult) -> float:
        key = (t_sym, d_str)
        if key in comp_cache:
            return comp_cache[key]
        pts = sorted_prices[t_sym]
        past_pts = [p for p in pts if p.date <= d_str]
        try:
            pit_f = fetch_point_in_time_fundamentals(
                ticker=t_sym,
                market=market,
                eval_date=d_str,
                prices_df=past_pts,
                sec_company_facts=sec_facts_cache.get(t_sym),
                use_sec_edgar=(sec_facts_cache.get(t_sym) is not None),
                ticker_obj=yf_preload_cache.get(t_sym),
            )
        except Exception:
            pit_f = None
        c_res = compute_deterministic_composite_score(
            quant_score=q_res.quant_score,
            fundamentals=pit_f,
            threshold=composite_score_threshold,
        )
        comp_cache[key] = c_res.composite_score
        return c_res.composite_score

    def _eval_ticker_on_date(t_sym: str, d_str: str) -> Optional[QuantCheckResult]:
        key = (t_sym, d_str)
        if key in eval_cache:
            return eval_cache[key]
        pts = sorted_prices[t_sym]
        # Binary-style fast slice of prices <= d_str
        # Find rightmost index with date <= d_str
        lo, hi = 0, len(pts)
        while lo < hi:
            mid = (lo + hi) // 2
            if pts[mid].date <= d_str:
                lo = mid + 1
            else:
                hi = mid
        if lo < 60:
            eval_cache[key] = None
            return None
        win_pts = pts[max(0, lo - lookback_days) : lo]
        sub_bnd = StockRawBundle(
            ticker=t_sym,
            name=bundles[t_sym].name,
            market=market,
            prices=win_pts,
        )
        try:
            res = evaluate_submartingale(sub_bnd, config=q_cfg)
        except Exception:
            res = None
        eval_cache[key] = res
        return res

    strategy_defs: List[Tuple[str, str, str, str, Callable[[str, str, QuantCheckResult], bool]]] = [
        (
            "daily_7gate",
            f"📅 期內每日分批・純 7 大關 (單檔上限 {int(round(cap_single * 100))}%)",
            "#059669",
            "solid",
            lambda _t, _d, q: q.is_statistically_submartingale,
        ),
        (
            "daily_quant",
            f"📅 期內每日分批・過 7 大關且 >= {quant_score_threshold:.0f} (上限 {int(round(cap_single * 100))}%)",
            "#0ea5e9",
            "dot",
            lambda _t, _d, q: q.is_statistically_submartingale and q.quant_score >= quant_score_threshold,
        ),
    ]
    if use_composite_gate:
        strategy_defs.append(
            (
                "daily_composite",
                f"📅 期內每日分批・綜合分數 >= {composite_score_threshold:.0f} (無 AI, 上限 {int(round(cap_single * 100))}%)",
                "#8b5cf6",
                "solid",
                lambda t_s, d_s, q: q.is_statistically_submartingale
                and q.quant_score >= quant_score_threshold
                and _get_composite_on_date(t_s, d_s, q) >= composite_score_threshold,
            )
        )

    periods_per_year = 252.0 / max(1.0, float(holding_days))
    rf_annual = 0.015 if market == "TW" else 0.040
    rf_per_period = rf_annual / periods_per_year

    valid_eval_dates: List[str] = []
    period_windows: Dict[str, List[tuple[int, str]]] = {}
    for d0 in eval_dates:
        # Locate first trading day >= d0 (guard against jumping years ahead when early history is missing)
        start_i = next((i for i, cd in enumerate(cal_dates) if cd >= d0), None)
        if start_i is None:
            continue
        if (date.fromisoformat(cal_dates[start_i]) - date.fromisoformat(d0)).days > 15:
            continue
        end_i = start_i + holding_days
        if end_i >= len(cal_dates):
            continue
        # Store (cal_idx, date_str) for each trading day in [T0, T0+H)
        win_days = [(i, cal_dates[i]) for i in range(start_i, end_i)]
        valid_eval_dates.append(d0)
        period_windows[d0] = win_days

    if not valid_eval_dates:
        return {"dates": [], "raw_dates": [], "strategies": [], "entries": []}

    num_dates = len(valid_eval_dates)
    total_years = num_dates / periods_per_year
    dates_with_start = ["起點 (1.0x)", *valid_eval_dates]

    out_strategies: List[Dict[str, Any]] = []
    entries_by_strategy: Dict[str, List[Dict[str, Any]]] = {
        "daily_7gate": [],
        "daily_quant": [],
        "daily_composite": [],
    }

    total_period_days = sum(len(period_windows[d0]) for d0 in valid_eval_dates)
    num_strategies = len(strategy_defs)
    total_sim_days = max(1, num_strategies * total_period_days)
    strategy_short_names = {
        "daily_7gate": "純 7 大關",
        "daily_quant": f"過 7 大關且 >= {quant_score_threshold:.0f}",
        "daily_composite": f"綜合分數 >= {composite_score_threshold:.0f}",
    }

    for s_idx, (s_key, s_label, s_color, s_dash, pred) in enumerate(strategy_defs):
        period_returns: List[float] = []
        capital_exposures: List[float] = []
        counts: List[int] = []
        equity_curve: List[float] = [1.0]
        trade_simple_rets: List[float] = []
        skipped_budget_count = 0
        eq = 1.0
        s_short = strategy_short_names.get(s_key, s_key)
        cum_days_before_period = 0

        for p_idx, d0 in enumerate(valid_eval_dates, start=1):
            win_days = period_windows[d0]
            win_len = len(win_days)
            allocated = 0.0
            invested: set[str] = set()
            p_ret = 0.0
            p_entries = 0
            last_entry_info: Optional[tuple[int, int, str, str]] = None

            for day_offset, (entry_cal_idx, t_day) in enumerate(win_days):
                global_day_idx = s_idx * total_period_days + cum_days_before_period + day_offset + 1
                _report_progress(
                    0.20 + 0.78 * (global_day_idx / total_sim_days),
                    f"策略 {s_idx + 1}/{num_strategies} [{s_short}] ｜ 切點 {d0}（第 {p_idx}/{num_dates} 期）｜ "
                    f"期內第 {day_offset + 1}/{win_len} 天 ({t_day})（總進度 {global_day_idx}/{total_sim_days} 天）",
                )
                if allocated >= 1.0 - 1e-6 or len(invested) >= len(bundles):
                    break
                # Each entry holds for a FULL holding_days (t_day -> t_day + H)
                exit_cal_idx = entry_cal_idx + holding_days
                if exit_cal_idx >= len(cal_dates):
                    continue
                exit_d = cal_dates[exit_cal_idx]

                budget_cap, reg_lbl = _get_regime_at(t_day)
                avail = max(0.0, budget_cap - allocated)
                if avail <= 1e-6:
                    continue

                newly_passed: List[tuple[str, QuantCheckResult]] = []
                for t_sym in bundles.keys():
                    if t_sym in invested:
                        continue
                    if t_day not in price_maps[t_sym] or exit_d not in price_maps[t_sym]:
                        continue
                    q_res = _eval_ticker_on_date(t_sym, t_day)
                    if q_res is not None and pred(t_sym, t_day, q_res):
                        newly_passed.append((t_sym, q_res))

                # Highest quant_score gets priority when remaining budget is limited
                newly_passed.sort(key=lambda item: item[1].quant_score, reverse=True)

                for t_sym, q_res in newly_passed:
                    if avail <= 1e-6:
                        skipped_budget_count += 1
                        continue
                    ewma_v = float(
                        q_res.ewma_volatility
                        if q_res.ewma_volatility is not None
                        else q_res.annualized_volatility
                    )
                    desired_w = min(cap_single, 0.13 / ewma_v) if ewma_v > 1e-6 else cap_single
                    alloc_w = min(avail, desired_w)
                    if alloc_w <= 1e-6:
                        skipped_budget_count += 1
                        continue

                    p_in = price_maps[t_sym][t_day]
                    p_out = price_maps[t_sym][exit_d]
                    if p_in <= 0.0 or p_out <= 0.0:
                        continue
                    gross_r = (p_out / p_in) - 1.0
                    net_r = ((1.0 + gross_r) * (1.0 - friction.exit_cost_rate) / (1.0 + friction.entry_cost_rate)) - 1.0

                    p_ret += alloc_w * net_r
                    allocated += alloc_w
                    avail = max(0.0, avail - alloc_w)
                    invested.add(t_sym)
                    p_entries += 1
                    last_entry_info = (day_offset + 1, entry_cal_idx, t_day, reg_lbl)
                    trade_simple_rets.append(float(net_r))

                    entry_row: Dict[str, Any] = {
                        "切點期別": d0,
                        "實際進場日": t_day,
                        "期內第幾天": day_offset + 1,
                        "實抱滿H日出場": exit_d,
                        "代號": t_sym,
                        "當日大盤體制": reg_lbl,
                        "量化分": round(q_res.quant_score, 1),
                    }
                    if use_composite_gate:
                        entry_row["綜合分數"] = round(_get_composite_on_date(t_sym, t_day, q_res), 1)
                    entry_row["配置權重"] = round(alloc_w, 4)
                    entry_row["進場價"] = round(p_in, 2)
                    entry_row["出場結算價"] = round(p_out, 2)
                    entry_row["扣摩擦淨報酬"] = round(float(net_r), 5)
                    entry_row["樣本外對數報酬"] = round(float(np.log(max(1e-9, 1.0 + net_r))), 5)
                    entries_by_strategy[s_key].append(entry_row)

            if idle_cash_sweep:
                idle_w_d = max(0.0, 1.0 - min(1.0, float(allocated)))
                t0_cap, t0_reg_lbl = _get_regime_at(win_days[0][1])
                if idle_w_d > 1e-6 and (p_entries >= 2 or t0_cap <= 1e-6):
                    # Park remaining cash for a FULL holding_days (H) starting from the trigger day:
                    # - BEAR: starts at Day 1 (T0); BULL/SIDEWAYS (>=2 entries): starts at the day the 2nd+ entry settled.
                    from services.rf_rate_provider import get_pit_risk_free_rate

                    if p_entries >= 2 and last_entry_info is not None:
                        sw_day_num, sw_cal_idx, sw_entry_date, sw_reg_lbl = last_entry_info
                    else:
                        sw_day_num, sw_cal_idx, sw_entry_date, sw_reg_lbl = (
                            1,
                            win_days[0][0],
                            win_days[0][1],
                            t0_reg_lbl,
                        )
                    pit_rf_ann_d = get_pit_risk_free_rate(sw_entry_date, market, allow_network=True)
                    sweep_net_r = max(0.0, (pit_rf_ann_d / periods_per_year) - 0.001)
                    p_ret += idle_w_d * sweep_net_r
                    sweep_exit_idx = min(len(cal_dates) - 1, sw_cal_idx + holding_days)
                    sweep_ticker_lbl = "💵 00864B (短債停泊)" if market == "TW" else "💵 SGOV (短債停泊)"
                    sweep_row: Dict[str, Any] = {
                        "切點期別": d0,
                        "實際進場日": sw_entry_date,
                        "期內第幾天": sw_day_num,
                        "實抱滿H日出場": cal_dates[sweep_exit_idx],
                        "代號": sweep_ticker_lbl,
                        "當日大盤體制": f"{sw_reg_lbl} (年率{pit_rf_ann_d:.2%})",
                        "量化分": float("nan"),
                    }
                    if use_composite_gate:
                        sweep_row["綜合分數"] = float("nan")
                    sweep_row["配置權重"] = round(float(idle_w_d), 4)
                    sweep_row["進場價"] = float("nan")
                    sweep_row["出場結算價"] = float("nan")
                    sweep_row["扣摩擦淨報酬"] = round(float(sweep_net_r), 5)
                    sweep_row["樣本外對數報酬"] = round(float(np.log(max(1e-9, 1.0 + sweep_net_r))), 5)
                    entries_by_strategy[s_key].append(sweep_row)
            period_returns.append(float(p_ret))
            capital_exposures.append(min(1.0, float(allocated)))
            counts.append(p_entries)
            eq *= max(1e-6, 1.0 + p_ret)
            equity_curve.append(round(eq, 6))
            cum_days_before_period += win_len

        p_arr = np.asarray(period_returns, dtype=float)
        cum_return = float(equity_curve[-1] - 1.0)
        eq_arr = np.asarray(equity_curve, dtype=float)
        run_max = np.maximum.accumulate(eq_arr)
        mdd = float(np.min((eq_arr - run_max) / np.where(run_max > 0.0, run_max, 1.0))) if len(eq_arr) > 0 else 0.0
        cagr = float(equity_curve[-1] ** (1.0 / total_years) - 1.0) if (total_years > 0.0 and equity_curve[-1] > 0.0) else 0.0

        sharpe: Optional[float] = None
        if num_dates >= 2 and len(trade_simple_rets) > 0:
            from services.rf_rate_provider import get_pit_risk_free_rate

            rf_vec_d = np.asarray(
                [
                    get_pit_risk_free_rate(period_windows[d_i][0][1], market, allow_network=True) / periods_per_year
                    for d_i in valid_eval_dates
                ],
                dtype=float,
            )
            ex_arr_d = p_arr - rf_vec_d
            std_ex_d = float(np.std(ex_arr_d, ddof=1))
            if std_ex_d * np.sqrt(periods_per_year) > 0.005:
                sharpe = float((float(np.mean(ex_arr_d)) / std_ex_d) * np.sqrt(periods_per_year))

        calmar_ratio: Optional[float] = None
        if trade_simple_rets:
            if abs(mdd) > 1e-12:
                calmar_ratio = float(cagr / abs(mdd))
            elif cagr > 1e-12:
                calmar_ratio = float("inf")
            else:
                calmar_ratio = 0.0

        total_trades = len(trade_simple_rets)
        if total_trades > 0:
            wins = [x for x in trade_simple_rets if x > 0.0]
            losses = [x for x in trade_simple_rets if x <= 0.0]
            win_rate = float(len(wins) / total_trades)
            if wins and losses:
                payoff_ratio: Optional[float] = float(np.mean(wins)) / abs(float(np.mean(losses)))
                profit_factor: Optional[float] = float(np.sum(wins)) / abs(float(np.sum(losses)))
            elif wins:
                payoff_ratio = float("inf")
                profit_factor = float("inf")
            else:
                payoff_ratio = 0.0
                profit_factor = 0.0
        else:
            win_rate = 0.0
            payoff_ratio = None
            profit_factor = None

        out_strategies.append(
            {
                "key": s_key,
                "label": s_label,
                "color": s_color,
                "dash": s_dash,
                "equity_curve": equity_curve,
                "period_returns": period_returns,
                "capital_exposures": capital_exposures,
                "counts": counts,
                "total_trades": total_trades,
                "skipped_budget_count": skipped_budget_count,
                "cumulative_return": cum_return,
                "cagr": cagr,
                "sharpe": sharpe,
                "mdd": mdd,
                "calmar_ratio": calmar_ratio,
                "win_rate": win_rate,
                "payoff_ratio": payoff_ratio,
                "profit_factor": profit_factor,
                "avg_capital_exposure": float(np.mean(capital_exposures)) if capital_exposures else 0.0,
                "avg_idle_cash": max(0.0, 1.0 - (float(np.mean(capital_exposures)) if capital_exposures else 0.0)),
                "cash_checkpoints": int(sum(1 for c in counts if c == 0)),
            }
        )

    _report_progress(1.0, f"期內每日分批模擬完成！（共掃描 {num_dates} 期 × {total_period_days} 個交易日樣本）")
    return {
        "dates": dates_with_start,
        "raw_dates": valid_eval_dates,
        "strategies": out_strategies,
        "entries": entries_by_strategy["daily_7gate"],
        "entries_quant": entries_by_strategy["daily_quant"],
        "entries_composite": entries_by_strategy["daily_composite"],
        "max_single_weight": cap_single,
        "use_regime_filter": use_regime_filter,
    }

