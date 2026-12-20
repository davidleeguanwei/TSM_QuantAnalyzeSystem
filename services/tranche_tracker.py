"""Active strategy tranche tracker for entry recording and holding-period maturity sell alerts.

Persists recorded system recommendations to `data/active_tranches.json`, calculates planned
exit dates by trading days (default 21 / 63 / 126 weekdays), identifies tranches due for
exit on or before today, and optionally syncs entries into `data/historical_ledger.json`.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from config import BASE_DIR
from models.schemas import AssetModeType, MarketType

DEFAULT_TRANCHES_PATH = BASE_DIR / "data" / "active_tranches.json"

TrancheStatus = Literal["OPEN", "CLOSED"]


class TrancheAllocationItem(BaseModel):
    """Single ticker allocation inside a recorded strategy tranche."""

    ticker: str
    name: str
    weight_pct: float = Field(ge=0.0, le=1.0, description="Portfolio weight (0.0~1.0)")
    invested_amount_twd: float = Field(default=0.0, ge=0.0, description="Estimated TWD allocated")
    entry_price_ref: Optional[float] = Field(default=None, description="Reference close price at signal")


class StrategyTranche(BaseModel):
    """Single recorded investment batch following a system screening recommendation."""

    tranche_id: str = Field(default_factory=lambda: f"tr-{uuid.uuid4().hex[:8]}")
    market: MarketType
    asset_mode: AssetModeType = "STOCK"
    signal_date: str = Field(description="Signal date YYYY-MM-DD")
    entry_date: str = Field(description="Actual/planned entry date YYYY-MM-DD")
    holding_trading_days: int = Field(default=63, ge=1, description="Holding period in trading days (21/63/126)")
    planned_exit_date: str = Field(description="Planned sell maturity date YYYY-MM-DD")
    total_invested_twd: float = Field(default=0.0, ge=0.0)
    regime_at_entry: str = Field(default="BULL")
    items: List[TrancheAllocationItem] = Field(default_factory=list)
    status: TrancheStatus = "OPEN"
    closed_date: Optional[str] = None
    note: Optional[str] = None
    synced_to_ledger: bool = False
    maturity_alert_sent_date: Optional[str] = None


def add_trading_days(start: date, trading_days: int) -> date:
    """Advance `start` by `trading_days` weekdays (Mon-Fri), skipping weekends."""
    if trading_days <= 0:
        return start
    cur = start
    added = 0
    while added < trading_days:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            added += 1
    return cur


def count_remaining_trading_days(from_date: date, target_date: date) -> int:
    """Count weekdays remaining from `from_date` to `target_date` (negative if overdue)."""
    if from_date == target_date:
        return 0
    step = 1 if target_date > from_date else -1
    cur = from_date
    days = 0
    while cur != target_date:
        cur += timedelta(days=step)
        if cur.weekday() < 5:
            days += step
    return days


def load_tranches(path: Path = DEFAULT_TRANCHES_PATH) -> List[StrategyTranche]:
    """Load recorded strategy tranches from JSON file."""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [StrategyTranche.model_validate(item) for item in raw]
    except Exception:
        return []


def save_tranches(tranches: List[StrategyTranche], path: Path = DEFAULT_TRANCHES_PATH) -> List[StrategyTranche]:
    """Persist strategy tranches sorted by entry_date descending (+ auto-sync to GitHub when configured)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(tranches, key=lambda t: (t.status != "OPEN", t.planned_exit_date, t.entry_date))
    payload = [t.model_dump(mode="json") for t in ordered]
    content_text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(content_text, encoding="utf-8")

    # Auto-sync to private GitHub repo ONLY when writing the production default tranches path
    try:
        if path.resolve() == DEFAULT_TRANCHES_PATH.resolve():
            from services.watchlist_sync import sync_repo_file_to_github

            open_cnt = sum(1 for t in ordered if t.status == "OPEN")
            sync_repo_file_to_github(
                rel_path="data/active_tranches.json",
                content_text=content_text,
                commit_message=f"chore(tranches): sync active tranches ({open_cnt} open, {len(ordered)} total)",
            )
    except Exception:
        pass
    return ordered


def record_strategy_tranche(
    market: MarketType,
    asset_mode: AssetModeType,
    items: List[TrancheAllocationItem],
    total_invested_twd: float,
    holding_trading_days: int = 63,
    entry_date: Optional[date] = None,
    signal_date: Optional[date] = None,
    regime_at_entry: str = "BULL",
    note: Optional[str] = None,
    synced_to_ledger: bool = False,
    path: Path = DEFAULT_TRANCHES_PATH,
) -> StrategyTranche:
    """Create and persist a new OPEN strategy tranche with automatic maturity date."""
    d_entry = entry_date or date.today()
    d_signal = signal_date or d_entry
    d_exit = add_trading_days(d_entry, holding_trading_days)
    tranche = StrategyTranche(
        market=market,
        asset_mode=asset_mode,
        signal_date=d_signal.isoformat(),
        entry_date=d_entry.isoformat(),
        holding_trading_days=holding_trading_days,
        planned_exit_date=d_exit.isoformat(),
        total_invested_twd=round(float(total_invested_twd), 2),
        regime_at_entry=regime_at_entry,
        items=items,
        status="OPEN",
        note=note,
        synced_to_ledger=synced_to_ledger,
    )
    existing = load_tranches(path)
    existing.append(tranche)
    save_tranches(existing, path)
    return tranche


def close_strategy_tranche(
    tranche_id: str,
    closed_date: Optional[date] = None,
    path: Path = DEFAULT_TRANCHES_PATH,
) -> Optional[StrategyTranche]:
    """Mark an OPEN strategy tranche as CLOSED."""
    tranches = load_tranches(path)
    updated: Optional[StrategyTranche] = None
    d_close = (closed_date or date.today()).isoformat()
    new_list: List[StrategyTranche] = []
    for t in tranches:
        if t.tranche_id == tranche_id:
            t = t.model_copy(update={"status": "CLOSED", "closed_date": d_close})
            updated = t
        new_list.append(t)
    if updated is not None:
        save_tranches(new_list, path)
    return updated


def delete_strategy_tranche(
    tranche_id: str,
    path: Path = DEFAULT_TRANCHES_PATH,
) -> bool:
    """Remove a recorded strategy tranche by ID."""
    tranches = load_tranches(path)
    remaining = [t for t in tranches if t.tranche_id != tranche_id]
    if len(remaining) == len(tranches):
        return False
    save_tranches(remaining, path)
    return True


def find_due_tranches(
    as_of: Optional[date] = None,
    market: Optional[MarketType] = None,
    path: Path = DEFAULT_TRANCHES_PATH,
) -> List[StrategyTranche]:
    """Return all OPEN tranches whose planned_exit_date <= as_of (due for selling)."""
    d_ref = (as_of or date.today()).isoformat()
    tranches = load_tranches(path)
    due: List[StrategyTranche] = []
    for t in tranches:
        if t.status != "OPEN":
            continue
        if market is not None and t.market != market:
            continue
        if t.planned_exit_date <= d_ref:
            due.append(t)
    due.sort(key=lambda t: t.planned_exit_date)
    return due


def mark_tranches_alerted(
    tranche_ids: List[str],
    alert_date: Optional[date] = None,
    path: Path = DEFAULT_TRANCHES_PATH,
) -> None:
    """Record the date when a maturity sell notification was dispatched."""
    if not tranche_ids:
        return
    id_set = set(tranche_ids)
    d_str = (alert_date or date.today()).isoformat()
    tranches = load_tranches(path)
    new_list = [
        t.model_copy(update={"maturity_alert_sent_date": d_str}) if t.tranche_id in id_set else t
        for t in tranches
    ]
    save_tranches(new_list, path)
