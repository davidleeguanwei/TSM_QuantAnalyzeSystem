"""Integration tests for Stage 4 funnel pipeline, JSON persistence, and notifier."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from models.schemas import (
    AgentEvaluationResult,
    FinalStockReport,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)
from services import notifier, pipeline


def _make_strong_bundle(ticker: str, name: str, seed: int) -> StockRawBundle:
    """Create a synthetic strong Submartingale StockRawBundle (passes all Stage 2 filters)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    daily_r = rng.normal(loc=0.35 * dt, scale=0.12 * np.sqrt(dt), size=251)
    closes = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(daily_r)]))

    start = date(2025, 1, 2)
    prices = [
        PricePoint(
            date=(start + timedelta(days=i)).isoformat(),
            open=float(c),
            high=float(c) * 1.005,
            low=float(c) * 0.995,
            close=float(c),
            volume=100_000,
        )
        for i, c in enumerate(closes)
    ]
    return StockRawBundle(ticker=ticker, name=name, market="US", prices=prices, news_snippets=[])


def test_funnel_throttling_and_report_persistence(tmp_path):
    """1 & 2. Funnel limits search & AI calls to top_n_for_ai=2 and persists valid JSON."""
    tickers = ["STK1", "STK2", "STK3", "STK4", "STK5"]
    # Use seeds known to produce strong Submartingale paths
    seeds = [4, 6, 13, 15, 22]
    bundles_map = {t: _make_strong_bundle(t, f"Company {t}", s) for t, s in zip(tickers, seeds)}

    fetch_calls = []

    def _fake_fetch_us(ticker: str, lookback_days: int = 365, fetch_news: bool = True):
        fetch_calls.append((ticker, fetch_news))
        return bundles_map[ticker]

    mock_search = MagicMock(return_value=["[2026-12-12] Strong earnings: Revenue beat expectations."])

    async def _fake_eval(bundle: StockRawBundle, quant: QuantCheckResult) -> FinalStockReport:
        ai_eval = AgentEvaluationResult(
            ticker=bundle.ticker,
            drift_continuation_score=8,
            fundamental_catalysts=["營收創歷史新高"],
            structural_risks=["短期估值波動"],
            submartingale_verdict="STRONG",
            reasoning_summary="基本面動能支撐正向漂移，期望值延續性高。",
        )
        return FinalStockReport(
            ticker=bundle.ticker,
            name=bundle.name,
            market=bundle.market,
            quant=quant,
            ai_eval=ai_eval,
            final_composite_score=round(0.5 * quant.quant_score + 0.5 * 80.0, 2),
        )

    mock_ai = AsyncMock(side_effect=_fake_eval)

    all_quant: list[QuantCheckResult] = []
    with (
        patch.object(pipeline, "fetch_us_stock", side_effect=_fake_fetch_us),
        patch.object(pipeline, "search_stock_news", mock_search),
        patch.object(pipeline, "evaluate_and_build_report", mock_ai),
    ):
        reports = pipeline.run_screening_pipeline(
            tickers=tickers,
            market="US",
            top_n_for_ai=2,
            save_report=True,
            reports_dir=tmp_path,
            quant_results_out=all_quant,
        )

    # Verify Step 1 fetched all 5 tickers with fetch_news=False
    assert len(fetch_calls) == 5
    assert all(fetch_news is False for _, fetch_news in fetch_calls)
    assert len(all_quant) == 5

    # Verify funnel throttling: search & AI called at most 2 times
    assert mock_search.call_count <= 2
    assert mock_ai.await_count <= 2
    assert len(reports) == 2

    # Verify JSON persistence and Pydantic deserialization
    expected_file = tmp_path / f"US_{date.today().isoformat()}.json"
    assert expected_file.exists()

    reloaded = pipeline.load_reports(expected_file)
    assert len(reloaded) == 2
    assert all(isinstance(r, FinalStockReport) for r in reloaded)
    assert [r.ticker for r in reloaded] == [r.ticker for r in reports]

    latest_path, latest_reports = pipeline.load_latest_reports(market="US", reports_dir=tmp_path)
    assert latest_path == expected_file
    assert len(latest_reports) == 2

    latest_quant_path, latest_quant = pipeline.load_latest_quant_results(market="US", reports_dir=tmp_path)
    assert latest_quant_path is not None and latest_quant_path.exists()
    assert len(latest_quant) == 5
    assert all(isinstance(q, QuantCheckResult) for q in latest_quant)


def test_notifier_formatting_and_dry_run_special_chars():
    """3. Dry-run alert filters qualified stocks, includes disclaimer, and escapes MarkdownV2."""
    quant_ok = QuantCheckResult(
        ticker="AT&T_TEST",
        market="US",
        sample_days=252,
        annualized_log_return=0.28,
        annualized_volatility=0.16,
        t_statistic=2.85,
        p_value=0.0024,
        sharpe_ratio=1.50,
        max_drawdown=-0.10,
        is_statistically_submartingale=True,
        quant_score=84.0,
    )
    qualified_report = FinalStockReport(
        ticker="AT&T_TEST",
        name="AT&T_Holdings (US)",
        market="US",
        quant=quant_ok,
        ai_eval=AgentEvaluationResult(
            ticker="AT&T_TEST",
            drift_continuation_score=8,
            fundamental_catalysts=["AI & 5G 營收成長率超預期 (YoY +25%)"],
            structural_risks=["資本支出_短期偏高"],
            submartingale_verdict="STRONG",
            reasoning_summary="基本面動能支撐正向漂移。",
        ),
        final_composite_score=82.0,
    )

    broken_report = FinalStockReport(
        ticker="BROKEN_CO",
        name="Broken Corp",
        market="US",
        quant=quant_ok.model_copy(update={"ticker": "BROKEN_CO"}),
        ai_eval=AgentEvaluationResult(
            ticker="BROKEN_CO",
            drift_continuation_score=2,
            fundamental_catalysts=[],
            structural_risks=["大客戶掉單"],
            submartingale_verdict="BROKEN",
            reasoning_summary="結構性破壞。",
        ),
        final_composite_score=26.0,
    )

    res = notifier.send_report(
        reports=[qualified_report, broken_report],
        market="US",
        total_count=20,
        report_date=date(2026, 12, 13),
        dry_run=True,
    )

    assert res["qualified_count"] == 1
    assert res["telegram_sent"] is False
    assert res["line_sent"] is False

    plain_msg = res["message"]
    assert "AT&T_TEST" in plain_msg
    assert "82.00" in plain_msg
    assert "BROKEN_CO" not in plain_msg
    assert "僅供量化研究參考，非投資建議" in plain_msg

    # Verify Telegram MarkdownV2 escaping prevents parse errors on '_' and special chars
    tg_msg = res["telegram_message"]
    assert r"AT&T\_TEST" in tg_msg
    assert r"82\.00" in tg_msg
    assert r"\(US\)" in tg_msg
    # Ensure no unescaped underscore remains in Telegram MarkdownV2 payload
    for idx, ch in enumerate(tg_msg):
        if ch == "_":
            assert idx > 0 and tg_msg[idx - 1] == "\\"
