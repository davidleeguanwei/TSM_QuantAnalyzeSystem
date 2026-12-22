"""CLI batch runner for automated daily TW/US Submartingale screening and notifications."""

from __future__ import annotations

import argparse
from datetime import date
import logging
from pathlib import Path
from typing import List, Optional

from config import BASE_DIR, settings
from engines.backtester import (
    BacktestConfig,
    format_backtest_summary_table,
    run_backtest,
)
from engines.dca_benchmark import (
    DCAConfig,
    generate_dca_markdown_report,
    run_dca_benchmark,
)
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    generate_markdown_report,
    run_strict_walk_forward_backtest,
)
from models.schemas import AssetModeType, FinalStockReport, MarketType, StockRawBundle
from services import notifier
from services.cache import load_cached_bundle, save_cached_bundle
from services.pipeline import load_watchlist_file, run_screening_pipeline
from services.tranche_tracker import find_due_tranches
from services.raw_dividend_fetcher import fetch_raw_portfolio_histories
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WATCHLISTS = {
    "TW": BASE_DIR / "configs" / "tw_watchlist.txt",
    "US": BASE_DIR / "configs" / "us_watchlist.txt",
    "ALL": BASE_DIR / "configs" / "daily_watchlist.txt",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submartingale Dual-Market (TW/US) Quantitative & AI Screening Runner"
    )
    parser.add_argument(
        "--market",
        type=str,
        choices=["TW", "US", "ALL"],
        required=True,
        help="Target market to scan (TW, US, or ALL for mixed TW+US watchlist).",
    )
    parser.add_argument(
        "--watchlist",
        type=str,
        default=None,
        help="Path to watchlist file (defaults to configs/{market}_watchlist.txt).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Top N statistically significant candidates sent to Stage 3 AI evaluation.",
    )
    parser.add_argument(
        "--p-value",
        type=float,
        default=0.05,
        help="One-tailed t-test significance level threshold (default: 0.05).",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Send daily screening alerts via Telegram / Line after completion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Format alert messages without dispatching to external messaging APIs.",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run zero-lookahead point-in-time historical backtest instead of live scan.",
    )
    parser.add_argument(
        "--eval-dates",
        type=str,
        default="2025-03-31,2025-06-30",
        help="Comma-separated historical T0 evaluation dates (YYYY-MM-DD) for --backtest.",
    )
    parser.add_argument(
        "--holding-days",
        type=int,
        default=126,
        help="Forward holding period in trading days for --backtest (default: 126).",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Disable blind AI evaluation during --backtest (pure Quant-Only, zero LLM cost).",
    )
    parser.add_argument(
        "--quant-threshold",
        type=float,
        default=60.0,
        help="Quant score threshold for Quant-Only vs Quant+AI comparison (default: 60.0).",
    )
    parser.add_argument(
        "--strict-wf",
        action="store_true",
        help="Run strict anti-cheat calendar-time Walk-Forward verification engine.",
    )
    parser.add_argument(
        "--asset-mode",
        type=str,
        choices=["AUTO", "STOCK", "ETF"],
        default="AUTO",
        help="Dual-track asset mode: AUTO (rule-based ETF vs STOCK split, zero AI), STOCK (12-1M/6-1M), or ETF (3M/6M/12M).",
    )
    parser.add_argument(
        "--max-single-weight",
        type=float,
        default=1.0,
        help="Maximum suggested weight per ticker (default: 1.0 = 100%%, range 0.05~1.0).",
    )
    parser.add_argument(
        "--enable-ai",
        action="store_true",
        help="Enable Stage 3 Tavily news & Gemini AI review on 7-gate winners (default: False = Pure Quant, zero AI quota).",
    )
    parser.add_argument(
        "--check-maturity",
        action="store_true",
        help="Only check open strategy tranches for holding-period maturity sell alerts.",
    )
    parser.add_argument(
        "--history-years",
        type=int,
        default=5,
        help="Total years of historical prices to load for --strict-wf (default: 5).",
    )
    parser.add_argument(
        "--dca",
        action="store_true",
        help="Run standalone Multi-Asset DCA Buy & Hold benchmark backtest.",
    )
    parser.add_argument(
        "--dca-allocation",
        type=str,
        default="0050.TW:0.6,0056.TW:0.4",
        help="Comma-separated ticker:weight pairs for --dca (e.g. '0050.TW:0.6,0056.TW:0.4').",
    )
    parser.add_argument(
        "--dca-start",
        type=str,
        default="2021-01-01",
        help="Start date YYYY-MM-DD for --dca.",
    )
    parser.add_argument(
        "--dca-end",
        type=str,
        default=date.today().isoformat(),
        help="End date YYYY-MM-DD for --dca.",
    )
    parser.add_argument(
        "--dca-amount",
        type=float,
        default=10000.0,
        help="Monthly total contribution amount for --dca (default: 10000).",
    )
    parser.add_argument(
        "--dca-day",
        type=int,
        default=10,
        help="Monthly investment day (1-31) for --dca (default: 10).",
    )
    return parser


def _parse_eval_dates(raw_dates: str) -> List[str]:
    """Parse and validate comma-separated YYYY-MM-DD evaluation dates."""
    parsed: List[str] = []
    for token in raw_dates.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        date.fromisoformat(cleaned)
        parsed.append(cleaned)
    return parsed


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    market: MarketType = args.market  # type: ignore[assignment]
    watchlist_path = Path(args.watchlist) if args.watchlist else DEFAULT_WATCHLISTS[market]

    if not watchlist_path.exists():
        logger.error("Watchlist file not found: %s", watchlist_path)
        return 1

    tickers = load_watchlist_file(watchlist_path)
    asset_mode: AssetModeType = args.asset_mode  # type: ignore[assignment]

    if args.dca:
        alloc: dict[str, float] = {}
        for pair in args.dca_allocation.split(","):
            sym, w_str = pair.split(":", 1)
            alloc[sym.strip().upper()] = float(w_str.strip())
        dca_cfg = DCAConfig(
            start_date=args.dca_start,
            end_date=args.dca_end,
            market=market,
            allocation=alloc,
            monthly_contribution=args.dca_amount,
            investment_day=args.dca_day,
            buy_fee_rate=0.001425 if market == "TW" else 0.0,
            fee_discount=0.6 if market == "TW" else 1.0,
            min_fee=1.0 if market == "TW" else 0.0,
            dividend_tax_rate=0.0 if market == "TW" else 0.30,
        )
        histories = fetch_raw_portfolio_histories(
            allocation=dca_cfg.allocation,
            market=dca_cfg.market,
            start_date=dca_cfg.start_date,
            end_date=dca_cfg.end_date,
        )
        dca_report = run_dca_benchmark(histories=histories, config=dca_cfg)
        md_out = generate_dca_markdown_report(dca_report)
        print(md_out)
        out_path = settings.REPORTS_DIR / f"dca_benchmark_{market}_{date.today().isoformat()}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md_out, encoding="utf-8")
        logger.info("Saved DCA benchmark report to %s", out_path)
        return 0

    if args.strict_wf:
        bt_cache = settings.CACHE_DIR / "strict_wf_history"
        lookback_cal_days = args.history_years * 365 + 60
        fetcher = fetch_tw_stock if market == "TW" else fetch_us_stock
        bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[market]

        def _get_hist(sym: str) -> Optional[StockRawBundle]:
            cached = load_cached_bundle(sym, cache_dir=bt_cache)
            if cached is not None and len(cached.prices) >= 250:
                return cached
            try:
                b = fetcher(ticker=sym, lookback_days=lookback_cal_days, fetch_news=False, use_cache=False, cache_dir=bt_cache)
                save_cached_bundle(b, cache_dir=bt_cache)
                return b
            except Exception as exc:
                logger.warning("Failed to load history for %s: %s", sym, exc)
                return None

        bm_bundle = _get_hist(bm_ticker)
        if bm_bundle is None:
            logger.error("Benchmark %s history unavailable.", bm_ticker)
            return 1

        bundles = {}
        for sym in tickers:
            b = _get_hist(sym)
            if b is not None:
                bundles[b.ticker] = b

        wf_cfg = WalkForwardConfig(
            market=market,
            asset_mode=asset_mode,
            holding_days=args.holding_days,
            rebalance_step_days=21,
            significance_level=args.p_value,
            friction=FrictionConfig.for_market(market, asset_mode),
        )
        wf_report = run_strict_walk_forward_backtest(
            asset_bundles=bundles,
            benchmark_bundle=bm_bundle,
            config=wf_cfg,
        )
        md_out = generate_markdown_report(wf_report)
        print(md_out)
        out_path = settings.REPORTS_DIR / f"strict_wf_{market}_{asset_mode}_{date.today().isoformat()}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md_out, encoding="utf-8")
        logger.info("Saved strict Walk-Forward report to %s", out_path)
        return 0

    if args.backtest:
        try:
            eval_dates = _parse_eval_dates(args.eval_dates)
        except ValueError as exc:
            logger.error("Invalid --eval-dates format (expected YYYY-MM-DD): %s", exc)
            return 1

        if not eval_dates:
            logger.error("At least one evaluation date must be provided via --eval-dates.")
            return 1

        enable_ai = not args.no_ai
        logger.info(
            "Starting %s zero-lookahead backtest for %d tickers | dates=%s | H=%d | AI=%s",
            market,
            len(tickers),
            eval_dates,
            args.holding_days,
            enable_ai,
        )
        bt_config = BacktestConfig(
            tickers=tickers,
            market=market,
            evaluation_dates=eval_dates,
            holding_days=args.holding_days,
            enable_ai_blind_test=enable_ai,
            quant_score_threshold=args.quant_threshold,
            significance_level=args.p_value,
            top_n_per_date=args.top_n if enable_ai else None,
        )
        summary = run_backtest(bt_config)
        print(format_backtest_summary_table(summary))
        return 0

    if args.check_maturity:
        due = find_due_tranches(market=None if args.market == "ALL" else market)
        m_res = notifier.send_maturity_alerts(due, dry_run=args.dry_run)
        logger.info(
            "Maturity check finished (due=%d, telegram=%s, line=%s, dry_run=%s).",
            m_res["due_count"],
            m_res["telegram_sent"],
            m_res["line_sent"],
            args.dry_run,
        )
        return 0

    def _run_single_market_daily(mkt: MarketType, mkt_tickers: List[str]) -> None:
        if not mkt_tickers:
            return
        logger.info(
            "Starting %s screening for %d tickers (mode=%s, top_n=%d, p_value<%.3f, max_w=%.0f%%)...",
            mkt,
            len(mkt_tickers),
            args.asset_mode,
            args.top_n,
            args.p_value,
            args.max_single_weight * 100.0,
        )
        regime_states: list = []
        reports: List[FinalStockReport] = run_screening_pipeline(
            tickers=mkt_tickers,
            market=mkt,
            top_n_for_ai=args.top_n,
            significance_level=args.p_value,
            save_report=True,
            asset_mode=args.asset_mode,  # type: ignore[arg-type]
            max_single_weight=args.max_single_weight,
            regime_state_out=regime_states,
            enable_ai=args.enable_ai,
        )
        detected_regime = regime_states[0] if regime_states else None

        logger.info("Screening finished (%s). Generated %d final reports.", mkt, len(reports))
        for rank, report in enumerate(reports, start=1):
            logger.info(
                "#%d %s (%s) | Score: %.2f | Quant: %.2f | Weight: %.1f%% | AI: %s (%d/10)",
                rank,
                report.ticker,
                report.name,
                report.final_composite_score,
                report.quant.quant_score,
                (report.quant.target_vol_weight or 0.0) * 100.0,
                report.ai_eval.submartingale_verdict,
                report.ai_eval.drift_continuation_score,
            )

        if args.notify or args.dry_run:
            res = notifier.send_report(
                reports=reports,
                market=mkt,
                total_count=len(mkt_tickers),
                dry_run=args.dry_run,
                regime_state=detected_regime,
            )
            logger.info(
                "Notification completed (%s | qualified=%d, telegram=%s, line=%s, dry_run=%s).",
                mkt,
                res["qualified_count"],
                res["telegram_sent"],
                res["line_sent"],
                args.dry_run,
            )
            due = find_due_tranches(market=mkt)
            if due:
                m_res = notifier.send_maturity_alerts(due, dry_run=args.dry_run)
                logger.info(
                    "Maturity sell alert dispatched (%s | due=%d, telegram=%s, line=%s).",
                    mkt,
                    m_res["due_count"],
                    m_res["telegram_sent"],
                    m_res["line_sent"],
                )

    if args.market == "ALL":
        tw_tickers = [t for t in tickers if t.upper().endswith(".TW") or t.upper().endswith(".TWO") or t.isdigit()]
        us_tickers = [t for t in tickers if t not in tw_tickers]
        _run_single_market_daily("US", us_tickers)
        _run_single_market_daily("TW", tw_tickers)
    else:
        _run_single_market_daily(market, tickers)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
