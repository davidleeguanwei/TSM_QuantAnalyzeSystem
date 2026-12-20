"""Unit tests for strategy tranche maturity tracking and upgraded Telegram mobile notifications."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from engines.regime_filter import MarketRegimeState
from models.schemas import AgentEvaluationResult, FinalStockReport, QuantCheckResult
from services import notifier
from services.tranche_tracker import (
    TrancheAllocationItem,
    add_trading_days,
    close_strategy_tranche,
    count_remaining_trading_days,
    delete_strategy_tranche,
    find_due_tranches,
    load_tranches,
    record_strategy_tranche,
)


def _make_sample_report(ticker: str = "SPY", weight: float = 0.25, score: float = 82.0) -> FinalStockReport:
    quant = QuantCheckResult(
        ticker=ticker,
        market="US",
        is_statistically_submartingale=True,
        sample_days=252,
        annualized_log_return=0.18,
        annualized_volatility=0.14,
        sharpe_ratio=1.2,
        t_statistic=2.4,
        p_value=0.008,
        max_drawdown=-0.10,
        quant_score=80.0,
        target_vol_weight=weight,
    )
    ai = AgentEvaluationResult(
        ticker=ticker,
        submartingale_verdict="STRONG",
        drift_continuation_score=8,
        fundamental_catalysts=["Earnings growth accelerating"],
        structural_risks=["Rate sensitivity"],
        reasoning_summary="Strong upward drift with healthy fundamentals.",
    )
    return FinalStockReport(
        ticker=ticker,
        name="SPDR S&P 500 ETF",
        market="US",
        quant=quant,
        ai_eval=ai,
        final_composite_score=score,
    )


def test_trading_days_advance_and_remaining_skip_weekends() -> None:
    # Friday 2026-12-18 + 1 trading day -> Monday 2026-12-21
    fri = date(2026, 12, 18)
    mon = add_trading_days(fri, 1)
    assert mon == date(2026, 12, 21)
    assert count_remaining_trading_days(fri, mon) == 1
    assert count_remaining_trading_days(mon, fri) == -1


def test_tranche_lifecycle_and_maturity_detection(tmp_path: Path) -> None:
    t_path = tmp_path / "active_tranches.json"
    entry = date(2026, 9, 1)
    tr = record_strategy_tranche(
        market="US",
        asset_mode="ETF",
        items=[TrancheAllocationItem(ticker="SPY", name="SPY", weight_pct=0.25, invested_amount_twd=25000.0)],
        total_invested_twd=25000.0,
        holding_trading_days=21,
        entry_date=entry,
        path=t_path,
    )
    assert tr.planned_exit_date == add_trading_days(entry, 21).isoformat()
    assert len(find_due_tranches(as_of=date(2026, 9, 15), path=t_path)) == 0
    due = find_due_tranches(as_of=date.fromisoformat(tr.planned_exit_date), path=t_path)
    assert len(due) == 1 and due[0].tranche_id == tr.tranche_id

    closed = close_strategy_tranche(tr.tranche_id, closed_date=date(2026, 10, 1), path=t_path)
    assert closed is not None and closed.status == "CLOSED"
    assert len(find_due_tranches(as_of=date(2026, 12, 20), path=t_path)) == 0
    assert delete_strategy_tranche(tr.tranche_id, path=t_path) is True
    assert load_tranches(t_path) == []


def test_notifier_includes_weights_regime_and_telegram_button_url() -> None:
    r1 = _make_sample_report("SPY", weight=0.40, score=84.0)
    r2 = _make_sample_report("GLD", weight=0.40, score=80.0)
    regime = MarketRegimeState(
        market="US",
        benchmark_ticker="SPY",
        as_of_date="2026-12-20",
        regime="SIDEWAYS",
        risk_multiplier=0.5,
        close_vs_ma200_pct=0.02,
        excess_mom_12m=0.05,
        vol_20d_ann=0.29,
        explanation="高波動降級為盤整警戒",
    )
    plain = notifier.format_plain_report(
        reports=[r1, r2],
        market="US",
        total_count=6,
        report_date=date(2026, 12, 20),
        regime_state=regime,
        app_url="https://quant.example.com",
    )
    assert "SIDEWAYS (盤整警戒)" in plain
    assert "建議總持股配置：50.0%｜保留現金：50.0%" in plain
    assert "建議權重：25.0%" in plain
    assert "https://quant.example.com/?market=US&autoload=1&section=live" in plain


def test_maturity_alert_dispatches_telegram_inline_button(tmp_path: Path) -> None:
    t_path = tmp_path / "tranches.json"
    tr = record_strategy_tranche(
        market="US",
        asset_mode="ETF",
        items=[TrancheAllocationItem(ticker="QQQ", name="QQQ", weight_pct=0.25, invested_amount_twd=30000.0)],
        total_invested_twd=30000.0,
        holding_trading_days=21,
        entry_date=date(2026, 11, 1),
        path=t_path,
    )
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with (
        patch.object(notifier.settings, "TELEGRAM_BOT_TOKEN", "fake-token"),
        patch.object(notifier.settings, "TELEGRAM_CHAT_ID", "123456"),
        patch.object(notifier.settings, "LINE_CHANNEL_ACCESS_TOKEN", None),
        patch.object(notifier.httpx, "post", return_value=mock_resp) as mock_post,
        patch("services.notifier.mark_tranches_alerted") as mock_mark,
    ):
        res = notifier.send_maturity_alerts(
            [tr],
            as_of=date(2026, 12, 20),
            dry_run=False,
            app_url="https://quant.example.com",
        )
    assert res["telegram_sent"] is True
    assert res["due_count"] == 1
    sent_payload = mock_post.call_args.kwargs["json"]
    assert "reply_markup" in sent_payload
    btn = sent_payload["reply_markup"]["inline_keyboard"][0][0]
    assert btn["url"] == "https://quant.example.com/?market=US&autoload=1&section=tranches"
    mock_mark.assert_called_once()


def test_zero_qualified_still_dispatches_telegram_with_report_link() -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with (
        patch.object(notifier.settings, "TELEGRAM_BOT_TOKEN", "fake-token"),
        patch.object(notifier.settings, "TELEGRAM_CHAT_ID", "123456"),
        patch.object(notifier.settings, "LINE_CHANNEL_ACCESS_TOKEN", None),
        patch.object(notifier.httpx, "post", return_value=mock_resp) as mock_post,
    ):
        res = notifier.send_report(
            reports=[],
            market="US",
            total_count=6,
            report_date=date(2026, 12, 20),
            dry_run=False,
            app_url="https://quant.example.com",
        )
    assert res["qualified_count"] == 0
    assert res["telegram_sent"] is True
    assert "今日沒有符合下鞅條件的標的" in res["message"]
    sent_payload = mock_post.call_args.kwargs["json"]
    btn = sent_payload["reply_markup"]["inline_keyboard"][0][0]
    assert btn["text"] == "📱 開啟系統查看詳細分析報告"
    assert btn["url"] == "https://quant.example.com/?market=US&autoload=1&section=live"
