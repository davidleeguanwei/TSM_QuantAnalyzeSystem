"""Unit tests for Historical Ledger strategy_tag grouping & isolated bucket filtering."""

from __future__ import annotations

from pathlib import Path

from models.schemas import HistoricalLedgerEvent
from services.portfolio_store import (
    add_ledger_event,
    export_ledger_to_csv,
    filter_events_by_strategy_tag,
    import_ledger_from_csv,
    load_ledger,
    save_ledger,
    update_ledger_notes,
)


def test_strategy_tag_propagates_to_auto_deposit_and_filters_cleanly(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"

    ev_dca = HistoricalLedgerEvent(
        event_id="ev-dca-1",
        date="2025-01-10",
        event_type="BUY",
        ticker="0056.TW",
        market="TW",
        shares=1000.0,
        price=35.0,
        fee=30.0,
        tax=0.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
        strategy_tag="核心被動 DCA",
    )
    add_ledger_event(
        ev_dca,
        ledger_path=ledger,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )

    ev_act = HistoricalLedgerEvent(
        event_id="ev-act-1",
        date="2025-01-15",
        event_type="BUY",
        ticker="KLAC",
        market="US",
        shares=1.0,
        price=700.0,
        fee=0.35,
        tax=0.0,
        currency="USD",
        fx_rate_to_twd=32.0,
        strategy_tag="主動下鞅策略",
    )
    all_events = add_ledger_event(
        ev_act,
        ledger_path=ledger,
        auto_fill_price=False,
        auto_fill_fx=False,
        auto_fill_fees=False,
        auto_deposit_for_buy=True,
    )

    dca_only = filter_events_by_strategy_tag(all_events, "核心被動 DCA")
    act_only = filter_events_by_strategy_tag(all_events, "主動下鞅策略")
    assert any(ev.ticker == "0056.TW" for ev in dca_only)
    assert all(ev.ticker != "KLAC" for ev in dca_only)
    assert any(ev.event_type == "DEPOSIT" for ev in dca_only)

    assert any(ev.ticker == "KLAC" for ev in act_only)
    assert all(ev.ticker != "0056.TW" for ev in act_only)
    assert any(ev.event_type == "DEPOSIT" for ev in act_only)


def test_update_ledger_tags_and_csv_roundtrip(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    ev = HistoricalLedgerEvent(
        event_id="ev-1",
        date="2025-02-01",
        event_type="DEPOSIT",
        cash_amount=50000.0,
        currency="TWD",
        fx_rate_to_twd=1.0,
    )
    save_ledger([ev], ledger_path=ledger)

    updated = update_ledger_notes({}, ledger_path=ledger, tag_updates={"ev-1": "主動下鞅策略"})
    assert updated[0].strategy_tag == "主動下鞅策略"

    csv_text = export_ledger_to_csv(updated)
    parsed = import_ledger_from_csv(csv_text, auto_fill_price=False, auto_fill_fx=False, auto_fill_fees=False)
    assert parsed[0].strategy_tag == "主動下鞅策略"

    cleared = update_ledger_notes({}, ledger_path=ledger, tag_updates={"ev-1": "未分類"})
    assert cleared[0].strategy_tag is None
    assert load_ledger(ledger)[0].strategy_tag is None


def test_filter_reconciles_missing_deposits_when_only_buy_is_tagged() -> None:
    """Regression test: user tags historical BUY events without tagging their old DEPOSIT events."""
    events = [
        HistoricalLedgerEvent(
            event_id="dep-old",
            date="2025-03-03",
            event_type="DEPOSIT",
            cash_amount=100000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
            strategy_tag=None,  # Left untagged!
        ),
        HistoricalLedgerEvent(
            event_id="buy-nvda",
            date="2025-03-03",
            event_type="BUY",
            ticker="NVDA",
            market="US",
            shares=20.0,
            price=120.0,
            fee=2.4,
            tax=0.0,
            currency="USD",
            fx_rate_to_twd=32.0,
            strategy_tag="既有長期部位",
        ),
    ]
    # Even if caller passes allow_margin=True, missing DEPOSIT must be reconciled instead of negative cash!
    filtered = filter_events_by_strategy_tag(events, "既有長期部位", allow_margin=True)
    deps = [e for e in filtered if e.event_type == "DEPOSIT"]
    assert len(deps) == 1
    assert abs(deps[0].cash_amount - (20.0 * 120.0 + 2.4)) < 1e-2
