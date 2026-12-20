"""Stage 4 end-to-end funnel screening pipeline and JSON report persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from pydantic import TypeAdapter

from config import settings
from engines.ai_evaluator import evaluate_and_build_report
from engines.quant_filter import QuantConfig, evaluate_batch
from engines.regime_filter import (
    DEFAULT_BENCHMARK_BY_MARKET,
    MarketRegimeState,
    classify_market_regime,
)
from models.exceptions import InsufficientDataError, InvalidPriceDataError
from models.schemas import (
    AgentEvaluationResult,
    AssetModeType,
    FinalStockReport,
    MarketType,
    QuantCheckResult,
    StockRawBundle,
)
from services.fundamental_fetcher import fetch_point_in_time_fundamentals
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock
from services.web_searcher import search_stock_news

logger = logging.getLogger(__name__)

_REPORT_LIST_ADAPTER = TypeAdapter(List[FinalStockReport])
_QUANT_LIST_ADAPTER = TypeAdapter(List[QuantCheckResult])


def parse_watchlist_text(raw_text: str) -> List[str]:
    """Parse newline- or comma-separated ticker symbols, ignoring comments and blanks."""
    tickers: List[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for token in re.split(r"[,\s;]+", line):
            sym = token.strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                tickers.append(sym)
    return tickers


def load_watchlist_file(path: Path) -> List[str]:
    """Load and deduplicate ticker symbols from a watchlist text file."""
    return parse_watchlist_text(path.read_text(encoding="utf-8"))


def save_reports(
    reports: List[FinalStockReport],
    market: str,
    report_date: Optional[date] = None,
    reports_dir: Optional[Path] = None,
) -> Path:
    """Persist FinalStockReport list to data/reports/{market}_{YYYY-MM-DD}.json."""
    target_dir = reports_dir or settings.REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_date = report_date or date.today()
    out_path = target_dir / f"{market.upper()}_{target_date.isoformat()}.json"

    payload = [r.model_dump(mode="json") for r in reports]
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %d final reports to %s", len(reports), out_path)
    return out_path


def load_reports(path: Path) -> List[FinalStockReport]:
    """Deserialize and validate FinalStockReport list from a JSON file."""
    raw_json = path.read_text(encoding="utf-8")
    return _REPORT_LIST_ADAPTER.validate_json(raw_json)


def load_latest_reports(
    market: Optional[str] = None,
    reports_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], List[FinalStockReport]]:
    """Find and load the most recent persisted report JSON file."""
    target_dir = reports_dir or settings.REPORTS_DIR
    if not target_dir.exists():
        return None, []

    pattern = f"{market.upper()}_*.json" if market and market.upper() != "ALL" else "*.json"
    candidates = sorted(target_dir.glob(pattern), key=lambda p: p.name, reverse=True)
    if not candidates:
        return None, []

    latest = candidates[0]
    return latest, load_reports(latest)


def save_quant_results(
    quant_results: List[QuantCheckResult],
    market: str,
    report_date: Optional[date] = None,
    reports_dir: Optional[Path] = None,
) -> Path:
    """Persist all scanned QuantCheckResult diagnostics to data/reports/quant/{market}_{YYYY-MM-DD}.json."""
    target_dir = (reports_dir or settings.REPORTS_DIR) / "quant"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_date = report_date or date.today()
    out_path = target_dir / f"{market.upper()}_{target_date.isoformat()}.json"

    payload = [q.model_dump(mode="json") for q in quant_results]
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %d quant diagnostic results to %s", len(quant_results), out_path)
    return out_path


def load_quant_results(path: Path) -> List[QuantCheckResult]:
    """Deserialize and validate QuantCheckResult list from a JSON file."""
    raw_json = path.read_text(encoding="utf-8")
    return _QUANT_LIST_ADAPTER.validate_json(raw_json)


def load_latest_quant_results(
    market: Optional[str] = None,
    reports_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], List[QuantCheckResult]]:
    """Find and load the most recent persisted quant diagnostic JSON file."""
    target_dir = (reports_dir or settings.REPORTS_DIR) / "quant"
    if not target_dir.exists():
        return None, []

    pattern = f"{market.upper()}_*.json" if market and market.upper() != "ALL" else "*.json"
    candidates = sorted(target_dir.glob(pattern), key=lambda p: p.name, reverse=True)
    if not candidates:
        return None, []

    latest = candidates[0]
    return latest, load_quant_results(latest)


_KNOWN_US_ETFS = frozenset(
    {
        "SPY", "VOO", "IVV", "QQQ", "QQQM", "VTI", "VT", "IWM", "DIA", "MDY",
        "GLD", "IAU", "SLV", "GDX", "USO", "DBC", "UNG",
        "TLT", "IEF", "SHY", "SGOV", "BIL", "BND", "AGG", "LQD", "HYG", "TIP", "MUB",
        "VNQ", "XLF", "XLK", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLC", "XLRE",
        "SMH", "SOXX", "ARKK", "JEPI", "JEPQ", "SCHD", "VIG", "VYM", "VXUS", "VWO",
        "EEM", "EFA", "EWJ", "EWT", "FXI", "KWEB", "CONY", "MSTY", "TSLY", "NVDY",
        "TQQQ", "SQQQ", "SOXL", "UPRO", "SPXU", "UVXY", "VIXY",
    }
)


def infer_asset_mode(ticker: str, name: str = "", market: MarketType = "US") -> AssetModeType:
    """Deterministic zero-AI rule to classify ETF vs. STOCK for AUTO dual-track screening."""
    sym = ticker.strip().upper()
    base = sym.replace(".TW", "").replace(".TWO", "")
    if market == "TW":
        return "ETF" if base.startswith("00") else "STOCK"
    if base in _KNOWN_US_ETFS:
        return "ETF"
    upper_name = (name or "").upper()
    if any(
        kw in upper_name
        for kw in (" ETF", "ETF ", "EXCHANGE TRADED", "INDEX FUND", "TRUST", "SPDR", "ISHARES", "VANGUARD", "INVESCO QQQ")
    ):
        return "ETF"
    return "STOCK"


async def run_screening_pipeline_async(
    tickers: List[str],
    market: MarketType,
    top_n_for_ai: int = 10,
    significance_level: float = 0.05,
    save_report: bool = True,
    reports_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    quant_results_out: Optional[List[QuantCheckResult]] = None,
    asset_mode: str = "STOCK",
    enforce_liquidity_guard: bool = False,
    enforce_fdr: bool = False,
    regime_state_out: Optional[List[MarketRegimeState]] = None,
    max_single_weight: float = 1.0,
    enable_ai: bool = True,
) -> List[FinalStockReport]:
    """Execute the 3-step Submartingale funnel pipeline asynchronously.

    Step 1: Pure price fetch (fetch_news=False) + Stage 2 batch quant evaluation.
    Step 2: Filter is_statistically_submartingale == True and keep Top N by quant_score.
    Step 3: Fetch F_t news only for Top N candidates and run Stage 3 AI evaluation.

    All evaluated QuantCheckResult items (both passed and rejected) are persisted when
    ``save_report=True`` and appended to ``quant_results_out`` if provided.
    """
    def _report_progress(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, pct)), msg)

    total = len(tickers)
    if total == 0:
        if save_report:
            save_reports([], market=market, reports_dir=reports_dir)
            save_quant_results([], market=market, reports_dir=reports_dir)
        return []

    # Step 1: Pure price fast screen (zero Tavily search cost)
    _report_progress(0.05, f"Step 1/3：擷取 {total} 檔 {market} 標的歷史還原權息股價...")
    fetcher = fetch_tw_stock if market == "TW" else fetch_us_stock
    bundles_by_ticker: Dict[str, StockRawBundle] = {}

    for idx, ticker in enumerate(tickers, start=1):
        try:
            bundle = await asyncio.to_thread(fetcher, ticker, 365, False)
            bundles_by_ticker[bundle.ticker] = bundle
        except (InsufficientDataError, InvalidPriceDataError) as exc:
            logger.warning("Skipping %s during Step 1: %s", ticker, exc)
        except Exception as exc:
            logger.warning("Unexpected error fetching %s during Step 1: %s", ticker, exc)
        _report_progress(0.05 + 0.35 * (idx / total), f"Step 1/3：已擷取 {idx}/{total} 檔行情 ({ticker})")

    if not bundles_by_ticker:
        if save_report:
            save_reports([], market=market, reports_dir=reports_dir)
            save_quant_results([], market=market, reports_dir=reports_dir)
        _report_progress(1.0, "無有效標的資料，掃描完成。")
        return []

    # Fetch benchmark for point-in-time market regime classification when requested
    detected_regime: Optional[MarketRegimeState] = None
    bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[market]
    if regime_state_out is not None or bm_ticker in bundles_by_ticker:
        try:
            bm_bundle = bundles_by_ticker.get(bm_ticker)
            if bm_bundle is None:
                bm_bundle = await asyncio.to_thread(fetcher, bm_ticker, 365, False)
            detected_regime = classify_market_regime(
                bm_bundle.prices,
                market=market,
                benchmark_ticker=bm_bundle.ticker,
            )
            if regime_state_out is not None:
                regime_state_out.append(detected_regime)
        except Exception as exc:
            logger.debug("Benchmark regime check skipped for %s (%s): %s", market, bm_ticker, exc)

    # Stage 2 deterministic dual-track quantitative screening
    _report_progress(0.45, f"Step 2/3：執行 {len(bundles_by_ticker)} 檔 ({asset_mode}) 雙軌 Submartingale 統計檢定...")
    regime_code = detected_regime.regime if detected_regime is not None else None
    if str(asset_mode).upper() == "AUTO":
        etf_bundles = [
            b for b in bundles_by_ticker.values() if infer_asset_mode(b.ticker, b.name, market) == "ETF"
        ]
        stock_bundles = [
            b for b in bundles_by_ticker.values() if infer_asset_mode(b.ticker, b.name, market) == "STOCK"
        ]
        quant_results: List[QuantCheckResult] = []
        if etf_bundles:
            quant_results.extend(
                evaluate_batch(
                    etf_bundles,
                    config=QuantConfig(
                        asset_mode="ETF",
                        significance_level=significance_level,
                        enforce_liquidity_guard=enforce_liquidity_guard,
                        enforce_fdr=enforce_fdr,
                        max_single_weight=max_single_weight,
                    ),
                    market_regime=regime_code,
                )
            )
        if stock_bundles:
            quant_results.extend(
                evaluate_batch(
                    stock_bundles,
                    config=QuantConfig(
                        asset_mode="STOCK",
                        significance_level=significance_level,
                        enforce_liquidity_guard=enforce_liquidity_guard,
                        enforce_fdr=enforce_fdr,
                        max_single_weight=max_single_weight,
                    ),
                    market_regime=regime_code,
                )
            )
        quant_results.sort(key=lambda q: (q.is_statistically_submartingale, q.quant_score), reverse=True)
    else:
        quant_cfg = QuantConfig(
            asset_mode=asset_mode,  # type: ignore[arg-type]
            significance_level=significance_level,
            enforce_liquidity_guard=enforce_liquidity_guard,
            enforce_fdr=enforce_fdr,
            max_single_weight=max_single_weight,
        )
        quant_results = evaluate_batch(
            list(bundles_by_ticker.values()),
            config=quant_cfg,
            market_regime=regime_code,
        )

    if quant_results_out is not None:
        quant_results_out.extend(quant_results)
    if save_report:
        save_quant_results(quant_results, market=market, reports_dir=reports_dir)

    # Step 2: Lock Top N statistically significant Submartingale candidates
    passed_quant = [q for q in quant_results if q.is_statistically_submartingale]
    top_candidates = passed_quant[:top_n_for_ai]

    if not top_candidates:
        if save_report:
            save_reports([], market=market, reports_dir=reports_dir)
        _report_progress(1.0, "無標的通過量化 Submartingale 初篩，掃描完成。")
        return []

    if not enable_ai:
        final_reports = []
        for quant_res in passed_quant:
            bundle = bundles_by_ticker[quant_res.ticker]
            pure_quant_eval = AgentEvaluationResult(
                ticker=bundle.ticker,
                drift_continuation_score=5,
                fundamental_catalysts=[],
                structural_risks=["純量化模式（未啟用 AI 過審，100% 依嚴格 7 大關下鞅濾網與波動定倉為準）"],
                submartingale_verdict="MODERATE",
                reasoning_summary="純量化模式：已通過全部 7 道下鞅統計濾網，未呼叫 Tavily 新聞與 Gemini AI 過審。",
            )
            final_reports.append(
                FinalStockReport(
                    ticker=bundle.ticker,
                    name=bundle.name,
                    market=bundle.market,
                    quant=quant_res,
                    ai_eval=pure_quant_eval,
                    final_composite_score=round(quant_res.quant_score, 2),
                    price_history=bundle.prices,
                    fundamentals=bundle.fundamentals,
                )
            )
        final_reports.sort(key=lambda r: r.final_composite_score, reverse=True)
        if save_report:
            save_reports(final_reports, market=market, reports_dir=reports_dir)
        _report_progress(1.0, f"純量化掃描完成！共 {len(final_reports)} 檔通過 7 大關（未呼叫 AI）。")
        return final_reports

    # Step 3: Enrich F_t news snippets and run Stage 3 AI evaluation only for Top N
    final_reports: List[FinalStockReport] = []
    n_top = len(top_candidates)
    for idx, quant_res in enumerate(top_candidates, start=1):
        bundle = bundles_by_ticker[quant_res.ticker]
        _report_progress(
            0.50 + 0.45 * ((idx - 0.5) / n_top),
            f"Step 3/3：檢索 {bundle.ticker} ({bundle.name}) 新聞資訊集與 AI 評估 ({idx}/{n_top})...",
        )
        try:
            if not bundle.news_snippets:
                bundle.news_snippets = await asyncio.to_thread(
                    search_stock_news,
                    bundle.ticker,
                    bundle.name,
                    bundle.market,
                )
        except Exception as exc:
            logger.warning("News search failed for %s; continuing with empty F_t: %s", bundle.ticker, exc)
            bundle.news_snippets = []

        try:
            if bundle.fundamentals is None:
                bundle.fundamentals = await asyncio.to_thread(
                    fetch_point_in_time_fundamentals,
                    bundle.ticker,
                    bundle.market,
                    date.today(),
                    bundle.prices,
                )
        except Exception as exc:
            logger.warning("Fundamentals fetch failed for %s; continuing without fundamentals: %s", bundle.ticker, exc)

        report = await evaluate_and_build_report(bundle=bundle, quant=quant_res)
        final_reports.append(report)

    final_reports.sort(key=lambda r: r.final_composite_score, reverse=True)

    if save_report:
        save_reports(final_reports, market=market, reports_dir=reports_dir)

    _report_progress(1.0, f"掃描完成！共產出 {len(final_reports)} 份最終評估報告。")
    return final_reports


def run_screening_pipeline(
    tickers: List[str],
    market: MarketType,
    top_n_for_ai: int = 10,
    significance_level: float = 0.05,
    save_report: bool = True,
    reports_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    quant_results_out: Optional[List[QuantCheckResult]] = None,
    asset_mode: str = "STOCK",
    enforce_liquidity_guard: bool = False,
    enforce_fdr: bool = False,
    regime_state_out: Optional[List[MarketRegimeState]] = None,
    max_single_weight: float = 1.0,
    enable_ai: bool = True,
) -> List[FinalStockReport]:
    """Synchronous entry point wrapping run_screening_pipeline_async."""
    return asyncio.run(
        run_screening_pipeline_async(
            tickers=tickers,
            market=market,
            top_n_for_ai=top_n_for_ai,
            significance_level=significance_level,
            save_report=save_report,
            reports_dir=reports_dir,
            progress_callback=progress_callback,
            quant_results_out=quant_results_out,
            asset_mode=asset_mode,
            enforce_liquidity_guard=enforce_liquidity_guard,
            enforce_fdr=enforce_fdr,
            regime_state_out=regime_state_out,
            max_single_weight=max_single_weight,
            enable_ai=enable_ai,
        )
    )
