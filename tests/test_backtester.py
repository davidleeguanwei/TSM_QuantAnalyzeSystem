"""Unit and integration tests for zero-lookahead historical backtester (engines/backtester.py)."""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import runner
from engines.backtester import (
    BacktestConfig,
    BacktestSummaryReport,
    anonymize_text,
    fetch_historical_blind_news,
    format_backtest_summary_table,
    run_backtest,
    simulate_intra_period_daily_entries,
    slice_historical_bundle,
)
from models.schemas import (
    AgentEvaluationResult,
    FinalStockReport,
    MarketType,
    PricePoint,
    QuantCheckResult,
    StockRawBundle,
)


def _make_synthetic_history_bundle(
    ticker: str,
    name: str,
    market: MarketType,
    start_date: str,
    n_business_days: int,
    daily_log_returns: np.ndarray,
    start_price: float = 100.0,
    live_news: list[str] | None = None,
) -> StockRawBundle:
    """Create a multi-year synthetic StockRawBundle over business days."""
    bdates = pd.bdate_range(start=start_date, periods=n_business_days)
    assert len(daily_log_returns) == n_business_days - 1
    closes = start_price * np.exp(np.concatenate([[0.0], np.cumsum(daily_log_returns)]))
    prices = [
        PricePoint(
            date=d.strftime("%Y-%m-%d"),
            open=float(c) * 0.998,
            high=float(c) * 1.005,
            low=float(c) * 0.995,
            close=float(c),
            volume=100_000,
        )
        for d, c in zip(bdates, closes)
    ]
    return StockRawBundle(
        ticker=ticker,
        name=name,
        market=market,
        prices=prices,
        news_snippets=live_news or [],
    )


def test_slice_historical_bundle_no_lookahead():
    """1. Strict anti-lookahead slicing: max date <= T0, exact H-day exit T1, no future news leak."""
    # ~2.5 years of business days covering 2024-01-02 through 2026-06+
    n_days = 620
    daily_r = np.full(n_days - 1, 0.001, dtype=np.float64)
    full_bundle = _make_synthetic_history_bundle(
        ticker="2330.TW",
        name="台積電",
        market="TW",
        start_date="2024-01-02",
        n_business_days=n_days,
        daily_log_returns=daily_r,
        start_price=500.0,
        live_news=["[2026-12-10] Future live news that must never leak into T0 slice"],
    )

    t0 = "2025-06-30"
    holding_days = 126
    sliced = slice_historical_bundle(
        full_bundle=full_bundle,
        eval_date=t0,
        holding_days=holding_days,
        lookback_days=365,
        reference_today=date(2026, 12, 13),
    )

    assert sliced is not None
    assert max(p.date for p in sliced.bundle.prices) <= t0
    assert min(p.date for p in sliced.bundle.prices) >= "2024-06-30"
    assert len(sliced.bundle.prices) >= 60
    assert sliced.bundle.news_snippets == []
    assert sliced.anchor_date <= t0
    assert sliced.exit_date > t0

    # Verify exact H-trading-day forward settlement and log return math
    expected_log_ret = float(np.log(sliced.price_at_t1 / sliced.price_at_t0))
    assert sliced.realized_log_return == pytest.approx(expected_log_ret, rel=1e-9)
    assert sliced.realized_log_return == pytest.approx(holding_days * 0.001, rel=1e-6)
    assert sliced.is_winner is True

    # Verify bilateral friction deduction reduces realized_log_return accurately for TW stocks
    sliced_net = slice_historical_bundle(
        full_bundle=full_bundle,
        eval_date=t0,
        holding_days=holding_days,
        lookback_days=365,
        reference_today=date(2026, 12, 13),
        apply_friction=True,
    )
    assert sliced_net is not None
    assert sliced_net.realized_log_return < sliced.realized_log_return
    assert sliced.realized_log_return - sliced_net.realized_log_return == pytest.approx(0.00786, abs=2e-4)

    # If T1 has not arrived relative to reference_today, slice must be skipped (None)
    unreached = slice_historical_bundle(
        full_bundle=full_bundle,
        eval_date=t0,
        holding_days=holding_days,
        reference_today=date(2025, 9, 1),
    )
    assert unreached is None


def test_anonymize_text_and_blind_news_timestamp_filter():
    """2. Blind anonymization regex and strict [T0-30d, T0] Tavily news timestamp filter."""
    # Exact spec verification case
    raw_tw = "台積電 (2330) 在 2025 年營收大增"
    masked_tw = anonymize_text(raw_tw, ticker="2330.TW", name="台積電")
    assert masked_tw == "目標公司 (ASSET_X) 在 [YEAR] 年營收大增"
    assert "台積電" not in masked_tw
    assert "2330" not in masked_tw
    assert "2025" not in masked_tw

    # ROC year + explicit share price masking
    raw_roc = "台積電 民國114年第一季法說會亮眼，113年毛利率攀升，外資目標價 1,250 元，收盤價 980 元。"
    masked_roc = anonymize_text(raw_roc, ticker="2330.TW", name="台積電", alias="ASSET_01")
    assert "台積電" not in masked_roc
    assert "114年" not in masked_roc
    assert "113年" not in masked_roc
    assert "1,250" not in masked_roc
    assert "980" not in masked_roc
    assert "目標公司 (ASSET_01)" in masked_roc
    assert "[YEAR]" in masked_roc
    assert "[PRICE]" in masked_roc

    # US stock ticker + company name + USD share price masking (revenue $35 billion preserved)
    raw_us = "NVIDIA (NVDA) reported 2025 Q1 revenue of $35 billion as shares traded at $135.50."
    masked_us = anonymize_text(raw_us, ticker="NVDA", name="NVIDIA Corporation", alias="ASSET_02")
    assert "NVIDIA" not in masked_us
    assert "NVDA" not in masked_us
    assert "2025" not in masked_us
    assert "$135.50" not in masked_us
    assert "目標公司 (ASSET_02)" in masked_us
    assert "$35 billion" in masked_us

    # Historical Tavily search: verify start_date/end_date args & hard filtering of > T0 / invalid dates
    mock_client = MagicMock()
    mock_client.search.side_effect = [
        {
            "results": [
                {
                    "url": "https://example.com/valid",
                    "title": "台積電 (2330) 在 2025 年法說會展望樂觀",
                    "published_date": "2025-06-20T09:00:00Z",
                    "content": "114年先進製程需求強勁。",
                },
                {
                    "url": "https://example.com/future",
                    "title": "台積電 2025 年 7 月營收揭曉",
                    "published_date": "2025-07-05",  # > T0 (must be dropped!)
                    "content": "未來數據不可外洩。",
                },
                {
                    "url": "https://example.com/undated",
                    "title": "無日期報導",
                    "published_date": None,  # unparseable (must be dropped!)
                    "content": "缺少時間戳。",
                },
            ]
        },
        {"results": []},
    ]

    blind_snippets = fetch_historical_blind_news(
        ticker="2330.TW",
        name="台積電",
        market="TW",
        eval_date="2025-06-30",
        alias="ASSET_01",
        client=mock_client,
    )

    first_kwargs = mock_client.search.call_args_list[0].kwargs
    assert first_kwargs["start_date"] == "2025-05-31"
    assert first_kwargs["end_date"] == "2025-06-30"
    assert len(blind_snippets) == 1
    assert "台積電" not in blind_snippets[0]
    assert "2330" not in blind_snippets[0]
    assert "2025" not in blind_snippets[0]
    assert "114年" not in blind_snippets[0]
    assert "未來數據" not in blind_snippets[0]
    assert "目標公司 (ASSET_01)" in blind_snippets[0]


def test_run_backtest_quant_only_and_ai_ablation_summary():
    """3. End-to-end synthetic 2-year backtest: Quant-Only stats + Quant+AI ablation & BROKEN hedge."""
    n_days = 540  # > 2 years of business days starting 2024-01-02
    rng_win = np.random.default_rng(4)
    rng_trap = np.random.default_rng(6)

    # Stock A (WIN_CO): steady strong Submartingale before & after T0 (wins out-of-sample)
    dt = 1.0 / 252.0
    r_win = rng_win.normal(loc=0.32 * dt, scale=0.10 * np.sqrt(dt), size=n_days - 1)
    bundle_win = _make_synthetic_history_bundle(
        ticker="WIN_CO",
        name="Winner Corp",
        market="US",
        start_date="2024-01-02",
        n_business_days=n_days,
        daily_log_returns=r_win,
    )

    # Stock B (TRAP_CO): strong Submartingale for first 330 business days (passes quant at T0),
    # then suffers structural collapse after T0 (loses out-of-sample)
    r_trap_up = rng_trap.normal(loc=0.34 * dt, scale=0.10 * np.sqrt(dt), size=325)
    r_trap_down = np.full(n_days - 1 - 325, -0.0025, dtype=np.float64)
    bundle_trap = _make_synthetic_history_bundle(
        ticker="TRAP_CO",
        name="Trap Corp",
        market="US",
        start_date="2024-01-02",
        n_business_days=n_days,
        daily_log_returns=np.concatenate([r_trap_up, r_trap_down]),
    )

    historical_bundles = {"WIN_CO": bundle_win, "TRAP_CO": bundle_trap}
    eval_dates = ["2025-03-31"]

    # --- Part A: Pure Quant-Only Backtest (enable_ai_blind_test=False) ---
    cfg_quant = BacktestConfig(
        tickers=["WIN_CO", "TRAP_CO"],
        market="US",
        evaluation_dates=eval_dates,
        holding_days=126,
        enable_ai_blind_test=False,
    )
    quant_report = run_backtest(
        config=cfg_quant,
        historical_bundles=historical_bundles,
        reference_today=date(2026, 12, 13),
    )

    assert isinstance(quant_report, BacktestSummaryReport)
    assert quant_report.total_signals == 2
    assert quant_report.overall_win_rate == pytest.approx(0.5)
    expected_mean = float(np.mean([r.realized_log_return for r in quant_report.records]))
    assert quant_report.mean_realized_log_return == pytest.approx(expected_mean)
    assert quant_report.quant_only_signals == 2
    assert quant_report.quant_only_win_rate == pytest.approx(0.5)
    assert quant_report.hybrid_signals == 0
    assert len(quant_report.per_date_summary) == 1

    # --- Part B: Quant + AI Blind Test Ablation (enable_ai_blind_test=True) ---
    observed_ai_inputs: list[tuple[str, str]] = []

    def _fake_blind_news(ticker, name, market, eval_date, alias, *args, **kwargs):
        if ticker == "TRAP_CO":
            return [f"[[YEAR]-03-20] 目標公司 ({alias}) 失去核心大客戶訂單，下季財測腰斬。"]
        return [f"[[YEAR]-03-20] 目標公司 ({alias}) 營收創新高，毛利率擴張。"]

    async def _fake_eval(bundle: StockRawBundle, quant: QuantCheckResult) -> FinalStockReport:
        observed_ai_inputs.append((bundle.ticker, bundle.name))
        # Ensure real ticker/name NEVER leak to AI evaluator
        assert "WIN_CO" not in bundle.ticker and "TRAP_CO" not in bundle.ticker
        assert "Winner" not in bundle.name and "Trap" not in bundle.name

        is_broken = any("失去核心大客戶" in s for s in bundle.news_snippets)
        if is_broken:
            ai_eval = AgentEvaluationResult(
                ticker=bundle.ticker,
                drift_continuation_score=2,
                fundamental_catalysts=[],
                structural_risks=["核心大客戶掉單"],
                submartingale_verdict="BROKEN",
                reasoning_summary="結構性破壞，正向漂移基礎已不成立。",
            )
            score = round(0.5 * (0.5 * quant.quant_score + 0.5 * 20.0), 2)
        else:
            ai_eval = AgentEvaluationResult(
                ticker=bundle.ticker,
                drift_continuation_score=9,
                fundamental_catalysts=["營收創歷史新高"],
                structural_risks=["短期波動"],
                submartingale_verdict="STRONG",
                reasoning_summary="基本面動能支撐正向漂移，期望值延續性高。",
            )
            score = round(0.5 * quant.quant_score + 0.5 * 90.0, 2)

        return FinalStockReport(
            ticker=bundle.ticker,
            name=bundle.name,
            market=bundle.market,
            quant=quant,
            ai_eval=ai_eval,
            final_composite_score=score,
        )

    cfg_ai = BacktestConfig(
        tickers=["WIN_CO", "TRAP_CO"],
        market="US",
        evaluation_dates=eval_dates,
        holding_days=126,
        enable_ai_blind_test=True,
    )

    with (
        patch("engines.backtester.fetch_historical_blind_news", side_effect=_fake_blind_news),
        patch("engines.backtester.evaluate_and_build_report", new=AsyncMock(side_effect=_fake_eval)),
    ):
        ai_report = run_backtest(
            config=cfg_ai,
            historical_bundles=historical_bundles,
            reference_today=date(2026, 12, 13),
        )

    assert len(observed_ai_inputs) == 2
    assert all(ticker.startswith("ASSET_") for ticker, _ in observed_ai_inputs)

    # Quant-Only kept both WIN_CO (+ret) and TRAP_CO (-ret) -> 50% win rate
    assert ai_report.quant_only_signals == 2
    assert ai_report.quant_only_win_rate == pytest.approx(0.5)

    # Quant + AI Filter rejected TRAP_CO (BROKEN) and kept WIN_CO (STRONG) -> 100% win rate!
    assert ai_report.hybrid_signals == 1
    assert ai_report.hybrid_win_rate == pytest.approx(1.0)
    assert ai_report.hybrid_mean_log_return > ai_report.quant_only_mean_log_return
    assert ai_report.strong_verdict_signals == 1
    assert ai_report.strong_verdict_win_rate == pytest.approx(1.0)
    assert ai_report.broken_verdict_signals == 1
    assert ai_report.broken_verdict_win_rate == pytest.approx(0.0)
    assert ai_report.broken_verdict_mean_log_return < 0.0

    table_text = format_backtest_summary_table(ai_report)
    assert "Quant-Only" in table_text
    assert "Quant + AI" in table_text
    assert "BROKEN" in table_text


def test_runner_cli_backtest_mode(tmp_path, capsys):
    """Verify runner.py --backtest CLI mode parses --eval-dates and prints comparison table."""
    wl = tmp_path / "us_wl.txt"
    wl.write_text("NVDA\nMSFT\n", encoding="utf-8")

    fake_summary = BacktestSummaryReport(
        total_signals=4,
        overall_win_rate=0.75,
        mean_realized_log_return=0.14,
        strong_verdict_win_rate=1.0,
        broken_verdict_win_rate=0.0,
        quant_only_signals=3,
        quant_only_win_rate=0.6667,
        quant_only_mean_log_return=0.11,
        hybrid_signals=2,
        hybrid_win_rate=1.0,
        hybrid_mean_log_return=0.22,
        strong_verdict_signals=2,
        strong_verdict_mean_log_return=0.22,
        broken_verdict_signals=1,
        broken_verdict_mean_log_return=-0.12,
    )

    with patch.object(runner, "run_backtest", return_value=fake_summary) as mock_bt:
        exit_code = runner.main(
            [
                "--market",
                "US",
                "--watchlist",
                str(wl),
                "--backtest",
                "--eval-dates",
                "2025-03-31,2025-06-30",
                "--no-ai",
            ]
        )

    assert exit_code == 0
    mock_bt.assert_called_once()
    passed_cfg: BacktestConfig = mock_bt.call_args.args[0]
    assert passed_cfg.market == "US"
    assert passed_cfg.tickers == ["NVDA", "MSFT"]
    assert passed_cfg.evaluation_dates == ["2025-03-31", "2025-06-30"]
    assert passed_cfg.enable_ai_blind_test is False

    stdout = capsys.readouterr().out
    assert "Quant-Only" in stdout
    assert "Quant + AI" in stdout
    assert "BROKEN" in stdout


def test_compute_checkpoint_portfolio_analytics():
    """Verify multi-checkpoint cumulative equity, dynamic exposure, Sharpe, MDD, Payoff & IR."""
    from engines.backtester import BacktestTradeRecord, compute_checkpoint_portfolio_analytics

    r_pos20 = float(np.log(1.20))
    r_neg10 = float(np.log(0.90))
    r_pos10 = float(np.log(1.10))

    records = [
        # T0 #1: Stock A passes 7-gate & >=60 (+20%), Stock B fails 7-gate (-10%)
        BacktestTradeRecord(
            eval_date="2025-03-31",
            exit_date="2025-09-30",
            ticker="A",
            price_at_t0=100.0,
            price_at_t1=120.0,
            realized_log_return=r_pos20,
            is_winner=True,
            quant_score=75.0,
            is_statistically_submartingale=True,
            target_vol_weight=0.35,
            final_composite_score=75.0,
        ),
        BacktestTradeRecord(
            eval_date="2025-03-31",
            exit_date="2025-09-30",
            ticker="B",
            price_at_t0=100.0,
            price_at_t1=90.0,
            realized_log_return=r_neg10,
            is_winner=False,
            quant_score=45.0,
            is_statistically_submartingale=False,
            final_composite_score=45.0,
        ),
        # T0 #2: Neither passes 7-gate (cash checkpoint for quant_only -> 0% return, 0% exposure)
        BacktestTradeRecord(
            eval_date="2025-06-30",
            exit_date="2025-12-31",
            ticker="A",
            price_at_t0=100.0,
            price_at_t1=90.0,
            realized_log_return=r_neg10,
            is_winner=False,
            quant_score=40.0,
            is_statistically_submartingale=False,
            final_composite_score=40.0,
        ),
        BacktestTradeRecord(
            eval_date="2025-06-30",
            exit_date="2025-12-31",
            ticker="B",
            price_at_t0=100.0,
            price_at_t1=110.0,
            realized_log_return=r_pos10,
            is_winner=True,
            quant_score=50.0,
            is_statistically_submartingale=False,
            final_composite_score=50.0,
        ),
    ]

    res = compute_checkpoint_portfolio_analytics(
        records=records,
        quant_score_threshold=60.0,
        holding_days=126,
        market="TW",
        max_single_weight=1.0,
    )
    assert res["dates"] == ["起點 (1.0x)", "2025-03-31", "2025-06-30"]
    by_key = {s["key"]: s for s in res["strategies"]}

    bm = by_key["all"]
    q = by_key["quant_only"]

    # Benchmark: T1 avg (+20% -10%)/2 = +5%, T2 avg (-10% +10%)/2 = 0% -> equity = [1.0, 1.05, 1.05]
    assert bm["equity_curve"] == pytest.approx([1.0, 1.05, 1.05], abs=1e-5)
    assert bm["exposures"] == pytest.approx([1.0, 1.0])
    assert bm["payoff_ratio"] == pytest.approx(1.5, abs=1e-4)  # avg win +15% / avg loss 10%
    assert bm["profit_factor"] == pytest.approx(1.5, abs=1e-4)

    # Quant-Only: T1 +20% (1/2 exposure), T2 cash 0% (0/2 exposure) -> equity = [1.0, 1.20, 1.20]
    assert q["equity_curve"] == pytest.approx([1.0, 1.20, 1.20], abs=1e-5)
    assert q["exposures"] == pytest.approx([0.5, 0.0])
    assert q["capital_exposures"] == pytest.approx([0.35, 0.0])
    assert q["avg_capital_exposure"] == pytest.approx(0.175)
    assert q["avg_idle_cash"] == pytest.approx(0.825)
    assert q["cash_checkpoints"] == 1
    assert q["mdd"] == pytest.approx(0.0)
    assert np.isinf(q["calmar_ratio"])  # positive return with zero drawdown
    assert q["excess_cumulative_return"] == pytest.approx(0.15, abs=1e-4)
    assert q["sharpe"] is not None
    assert q["beat_benchmark_rate"] == pytest.approx(0.5)

    # Now test vol_regime mode: T1 has target_vol_weight=0.35 under BULL (1.0) -> +20% * 0.35 = +7.0%
    res_vr_bull = compute_checkpoint_portfolio_analytics(
        records=records,
        quant_score_threshold=60.0,
        holding_days=126,
        market="TW",
        sizing_mode="vol_regime",
        regime_multipliers_by_date={"2025-03-31": 1.0, "2025-06-30": 0.5},
    )
    q_vr = {s["key"]: s for s in res_vr_bull["strategies"]}["quant_only"]
    assert q_vr["equity_curve"] == pytest.approx([1.0, 1.07, 1.07], abs=1e-5)
    assert q_vr["capital_exposures"] == pytest.approx([0.35, 0.0])

    # Under max_single_weight=0.25 at T1 -> capped at 25% (+20% * 0.25 = +5.0%)
    res_vr_cap = compute_checkpoint_portfolio_analytics(
        records=records,
        quant_score_threshold=60.0,
        holding_days=126,
        market="TW",
        sizing_mode="vol_regime",
        regime_multipliers_by_date={"2025-03-31": 1.0, "2025-06-30": 0.5},
        max_single_weight=0.25,
    )
    q_cap = {s["key"]: s for s in res_vr_cap["strategies"]}["quant_only"]
    assert q_cap["equity_curve"] == pytest.approx([1.0, 1.05, 1.05], abs=1e-5)
    assert q_cap["capital_exposures"] == pytest.approx([0.25, 0.0])

    # Under BEAR (0.0) at T1 -> forced 0% exposure & 0% return
    res_vr_bear = compute_checkpoint_portfolio_analytics(
        records=records,
        quant_score_threshold=60.0,
        holding_days=126,
        market="TW",
        sizing_mode="vol_regime",
        regime_multipliers_by_date={"2025-03-31": 0.0, "2025-06-30": 0.0},
    )
    q_bear = {s["key"]: s for s in res_vr_bear["strategies"]}["quant_only"]
    assert q_bear["equity_curve"] == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)
    assert q_bear["capital_exposures"] == pytest.approx([0.0, 0.0])


def test_simulate_intra_period_daily_entries_respects_budget_and_no_duplicates():
    """Verify intra-period daily staggered entries allocate without duplicating tickers or exceeding 100%."""
    rng = np.random.default_rng(21)
    n_days = 360
    dt = 1.0 / 252.0
    bm = _make_synthetic_history_bundle(
        "SPY", "SPY", "US", "2024-01-02", n_days, rng.normal(0.18 * dt, 0.08 * np.sqrt(dt), size=n_days - 1)
    )
    s1 = _make_synthetic_history_bundle(
        "AAA", "AAA", "US", "2024-01-02", n_days, rng.normal(0.35 * dt, 0.10 * np.sqrt(dt), size=n_days - 1)
    )
    s2 = _make_synthetic_history_bundle(
        "BBB", "BBB", "US", "2024-01-02", n_days, rng.normal(0.32 * dt, 0.10 * np.sqrt(dt), size=n_days - 1)
    )
    s3 = _make_synthetic_history_bundle(
        "CCC", "CCC", "US", "2024-01-02", n_days, rng.normal(0.30 * dt, 0.10 * np.sqrt(dt), size=n_days - 1)
    )
    res = simulate_intra_period_daily_entries(
        tickers=["AAA", "BBB", "CCC"],
        market="US",
        evaluation_dates=["2025-02-03", "2025-03-04"],
        holding_days=21,
        max_single_weight=0.40,
        quant_score_threshold=60.0,
        use_regime_filter=True,
        historical_bundles={"AAA": s1, "BBB": s2, "CCC": s3},
        benchmark_bundle=bm,
    )
    assert len(res["strategies"]) == 2
    s_7g = res["strategies"][0]
    assert len(s_7g["equity_curve"]) == len(res["raw_dates"]) + 1
    assert all(0.0 <= exp <= 1.0 + 1e-6 for exp in s_7g["capital_exposures"])
    seen_pairs = set()
    for e in res["entries"]:
        pair = (e["切點期別"], e["代號"])
        assert pair not in seen_pairs
        seen_pairs.add(pair)


