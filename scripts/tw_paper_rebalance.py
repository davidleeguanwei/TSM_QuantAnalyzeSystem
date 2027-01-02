"""Taiwan Stock Automated Paper Trading Rebalancer (Yuanta Securities Fee Standard).

Implements a strict 50/50 side-by-side forward paper test on Taiwan equities:
  - 50% Core Passive DCA (`核心被動 DCA`): buys `0050.TW` monthly (Yuanta DCA promo NT$1 flat fee)
  - 50% Active Submartingale (`主動下鞅策略`): scans dynamic `configs/tw_top100_watchlist.txt`
    with production `C2_v13` (`alpha=0.10`, `target_vol=0.13`, `max_single_weight=0.25`,
    `holding_days=21`, `|MDD|/σ <= 1.25x`, dynamic TW CBC Rf, `0050.TW` market regime filter),
    and sweeps idle cash to `00864B.TWO` (bond ETF, 0% securities tax).

Yuanta Securities Realistic Friction Model:
  - Electronic commission: 0.1425% * 0.6 (Yuanta standard 6折), min NT$1 (odd-lot <1000 shares) / NT$20 (round-lot >=1000)
  - Regular DCA (`0050.TW` BUY_DCA): flat NT$1 fee (Yuanta official DCA promo)
  - Sell securities tax: 0.30% (TW stocks), 0.10% (equity ETF), 0.00% (bond ETF `00864B.TWO`)
  - Open slippage: 0.10% (TW stocks), 0.05% (ETFs)

Persists events to `data/tw_paper_ledger.json` (visualized in Tab 3) and state to
`data/tw_paper_rebalance_state.json`. Never touches real `data/historical_ledger.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR
from engines.quant_filter import QuantConfig, evaluate_batch
from engines.regime_filter import MarketRegimeState, classify_market_regime
from models.schemas import HistoricalLedgerEvent, QuantCheckResult
from services.fx_fetcher import lookup_ticker_name
from services.portfolio_store import TW_PAPER_LEDGER_PATH, add_ledger_event, generate_event_id, load_ledger
from services.tw_fetcher import fetch_tw_stock

DEFAULT_TW_WATCHLIST_PATH = BASE_DIR / "configs" / "tw_top100_watchlist.txt"
DEFAULT_TW_STATE_PATH = BASE_DIR / "data" / "tw_paper_rebalance_state.json"

TAG_CORE_DCA = "核心被動 DCA"
TAG_ACTIVE_SUBMARTINGALE = "主動下鞅策略"

TWActionType = Literal["SELL_EXIT", "HOLD_ROLLOVER", "BUY_NEW", "BUY_DCA", "BUY_SWEEP", "SELL_SWEEP"]

# Bond ETFs exempt from TW securities transaction tax
TW_TAX_EXEMPT_BOND_ETFS = {"00864B.TWO", "00864B.TW", "00679B.TWO", "00687B.TWO", "00720B.TWO", "00795B.TWO"}


def normalize_tw_ticker(sym: str) -> str:
    s = sym.strip().upper()
    if not s:
        return ""
    if s.endswith(".TW") or s.endswith(".TWO"):
        return s
    return f"{s}.TW"


def is_tw_etf(sym: str) -> bool:
    base = sym.strip().upper().split(".")[0]
    return base.startswith("00")


def calc_yuanta_tw_friction(
    ticker: str,
    side: Literal["BUY", "SELL"],
    shares: int,
    raw_price_twd: float,
    commission_discount: float = 0.60,
    is_dca_promo: bool = False,
) -> Tuple[float, float, float, float]:
    """Return (exec_price_twd, commission_twd, tax_twd, total_fee_twd) under Yuanta Securities rules."""
    sym = normalize_tw_ticker(ticker)
    etf = is_tw_etf(sym)
    slip = 0.0005 if etf else 0.0010
    exec_price = raw_price_twd * (1.0 + slip) if side == "BUY" else raw_price_twd * (1.0 - slip)
    exec_price = round(float(exec_price), 2)
    gross = exec_price * int(shares)

    if side == "BUY" and is_dca_promo:
        commission = 1.0
    else:
        min_fee = 20.0 if int(shares) >= 1000 else 1.0
        raw_comm = math.floor(gross * 0.001425 * float(commission_discount))
        commission = float(max(min_fee, raw_comm))

    tax = 0.0
    if side == "SELL":
        if sym in TW_TAX_EXEMPT_BOND_ETFS:
            tax_rate = 0.0
        elif etf:
            tax_rate = 0.001
        else:
            tax_rate = 0.003
        tax = float(math.floor(gross * tax_rate))

    total_fee = round(commission + tax, 2)
    return exec_price, round(commission, 2), round(tax, 2), total_fee


@dataclass
class TwPaperPosition:
    ticker: str
    entry_date: str
    shares: int
    avg_price_twd: float
    period_month: str


@dataclass
class TwPaperState:
    current_period_month: Optional[str] = None
    period_payday_deposited: bool = False
    period_scan_stopped: bool = False
    settled_cash_twd: float = 0.0
    last_dca_executed_month: Optional[str] = None
    dca_pending_cash_twd: float = 0.0
    sweep_ticker: Optional[str] = None
    sweep_shares: int = 0
    sweep_avg_price_twd: float = 0.0
    positions: Dict[str, TwPaperPosition] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["positions"] = {k: asdict(v) for k, v in self.positions.items()}
        return d

    @classmethod
    def from_dict(cls, data: Dict) -> "TwPaperState":
        pos_raw = data.get("positions") or {}
        positions = {k: TwPaperPosition(**v) for k, v in pos_raw.items()}
        return cls(
            current_period_month=data.get("current_period_month"),
            period_payday_deposited=bool(data.get("period_payday_deposited", False)),
            period_scan_stopped=bool(data.get("period_scan_stopped", False)),
            settled_cash_twd=float(data.get("settled_cash_twd", 0.0)),
            last_dca_executed_month=data.get("last_dca_executed_month"),
            dca_pending_cash_twd=float(data.get("dca_pending_cash_twd", 0.0)),
            sweep_ticker=data.get("sweep_ticker"),
            sweep_shares=int(data.get("sweep_shares", 0)),
            sweep_avg_price_twd=float(data.get("sweep_avg_price_twd", 0.0)),
            positions=positions,
        )


@dataclass
class TwPlannedOrder:
    action: TWActionType
    ticker: str
    shares: int
    raw_price_twd: float
    exec_price_twd: float
    commission_twd: float
    tax_twd: float
    total_fee_twd: float
    est_amount_twd: float
    strategy_tag: str
    reason: str
    quant_score: Optional[float] = None


@dataclass
class TwRebalancePlan:
    run_date: str
    regime_state: MarketRegimeState
    dca_fresh_deposit_twd: float
    active_fresh_deposit_twd: float
    active_budget_twd: float
    orders: List[TwPlannedOrder]
    notes: List[str]
    next_state: TwPaperState


def count_trading_days_between(start_iso: str, end_iso: str) -> int:
    start_dt = date.fromisoformat(start_iso)
    end_dt = date.fromisoformat(end_iso)
    if end_dt <= start_dt:
        return 0
    return int(np.busday_count(start_dt.isoformat(), end_dt.isoformat()))


def load_tw_watchlist(path: Path = DEFAULT_TW_WATCHLIST_PATH) -> List[str]:
    if not path.exists():
        return []
    out: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        sym = normalize_tw_ticker(ln.split()[0])
        if sym and sym not in out:
            out.append(sym)
    return out


def load_tw_state(path: Path = DEFAULT_TW_STATE_PATH) -> TwPaperState:
    if not path.exists():
        return TwPaperState()
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return TwPaperState()
    return TwPaperState.from_dict(json.loads(raw))


def save_tw_state(state: TwPaperState, path: Path = DEFAULT_TW_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def build_tw_paper_rebalance_plan(
    run_date: date,
    state: TwPaperState,
    active_watchlist: Sequence[str],
    quant_results: Sequence[QuantCheckResult],
    latest_prices_twd: Dict[str, float],
    regime_state: MarketRegimeState,
    monthly_budget_twd: float = 50000.0,
    dca_split_ratio: float = 0.50,
    dca_ticker: str = "0050.TW",
    cash_sweep_ticker: Optional[str] = "00864B.TWO",
    payday_day: int = 5,
    holding_days: int = 21,
    min_quant_score: float = 60.0,
    max_single_weight: float = 0.25,
    target_vol: float = 0.13,
    min_holdings_to_stop: int = 2,
    commission_discount: float = 0.60,
    force_payday: bool = False,
) -> TwRebalancePlan:
    """Pure, deterministic TW paper trading planner (100% offline-testable)."""
    run_iso = run_date.isoformat()
    month_str = run_iso[:7]
    notes: List[str] = []
    orders: List[TwPlannedOrder] = []

    dca_sym = normalize_tw_ticker(dca_ticker)
    sweep_sym = normalize_tw_ticker(cash_sweep_ticker) if cash_sweep_ticker else None
    quant_by_ticker: Dict[str, QuantCheckResult] = {normalize_tw_ticker(q.ticker): q for q in quant_results}

    def _passes_entry(sym: str) -> Tuple[bool, Optional[QuantCheckResult]]:
        q = quant_by_ticker.get(normalize_tw_ticker(sym))
        if q is None:
            return False, None
        ok = bool(q.is_statistically_submartingale) and float(q.quant_score) >= float(min_quant_score)
        if regime_state.risk_multiplier <= 0.0:
            ok = False
        return ok, q

    # 1. Check payday cycle (first time on/after payday_day in a new YYYY-MM, or force_payday)
    is_new_period = (force_payday or run_date.day >= payday_day) and (state.current_period_month != month_str)
    active_period_month = month_str if (force_payday or run_date.day >= payday_day) else (state.current_period_month or month_str)

    # 2. Evaluate existing active holdings for maturity (H >= 21 trading days)
    projected_cash = float(state.settled_cash_twd)
    kept_positions: Dict[str, TwPaperPosition] = {}

    for sym, pos in sorted(state.positions.items()):
        if pos.shares <= 0:
            continue
        held_days = count_trading_days_between(pos.entry_date, run_iso)
        raw_px = float(latest_prices_twd.get(sym, pos.avg_price_twd))
        passed_now, q_now = _passes_entry(sym)

        if held_days >= holding_days:
            if passed_now:
                orders.append(
                    TwPlannedOrder(
                        action="HOLD_ROLLOVER",
                        ticker=sym,
                        shares=pos.shares,
                        raw_price_twd=raw_px,
                        exec_price_twd=raw_px,
                        commission_twd=0.0,
                        tax_twd=0.0,
                        total_fee_twd=0.0,
                        est_amount_twd=round(pos.shares * raw_px, 2),
                        strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                        reason=f"已持有 {held_days} 交易日到期且仍通過 C2_v13（量化分 {q_now.quant_score:.1f}），無縫續抱免重複扣稅費",
                        quant_score=(q_now.quant_score if q_now else None),
                    )
                )
                kept_positions[sym] = TwPaperPosition(
                    ticker=sym,
                    entry_date=run_iso,
                    shares=pos.shares,
                    avg_price_twd=pos.avg_price_twd,
                    period_month=active_period_month,
                )
            else:
                exec_px, comm, tax, fee = calc_yuanta_tw_friction(sym, "SELL", pos.shares, raw_px, commission_discount)
                proceeds = round(pos.shares * exec_px - fee, 2)
                projected_cash += proceeds
                fail_reason = (
                    "大盤轉 BEAR 空頭"
                    if regime_state.risk_multiplier <= 0.0
                    else (f"未通過 7 關或量化分 < {min_quant_score:.0f}" if q_now else "移出觀察池")
                )
                orders.append(
                    TwPlannedOrder(
                        action="SELL_EXIT",
                        ticker=sym,
                        shares=pos.shares,
                        raw_price_twd=raw_px,
                        exec_price_twd=exec_px,
                        commission_twd=comm,
                        tax_twd=tax,
                        total_fee_twd=fee,
                        est_amount_twd=proceeds,
                        strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                        reason=f"持有滿 {held_days} 交易日到期出場（{fail_reason}）",
                        quant_score=(q_now.quant_score if q_now else None),
                    )
                )
        else:
            kept_positions[sym] = pos

    # 3. Monthly payday deposits (50% Core DCA 0050.TW + 50% Active C2_v13)
    dca_ratio = max(0.0, min(1.0, float(dca_split_ratio)))
    dca_fresh = 0.0
    active_fresh = 0.0
    period_payday_deposited = state.period_payday_deposited
    period_scan_stopped = state.period_scan_stopped
    last_dca_month = state.last_dca_executed_month
    dca_pending = float(state.dca_pending_cash_twd)

    if is_new_period:
        dca_fresh = round(float(monthly_budget_twd) * dca_ratio, 2)
        active_fresh = round(float(monthly_budget_twd) - dca_fresh, 2)
        dca_pending += dca_fresh
        projected_cash += active_fresh
        period_payday_deposited = True
        period_scan_stopped = False
        notes.append(
            f"發薪日 T0 入金 NT${monthly_budget_twd:,.0f}：核心被動 DCA ({dca_sym}) NT${dca_fresh:,.0f} + "
            f"主動 C2_v13 預算 NT${active_fresh:,.0f}。"
        )

    # 4. Execute Core Passive DCA (0050.TW) with Yuanta NT$1 flat promo fee
    if dca_pending >= 100.0 and last_dca_month != active_period_month:
        dca_raw = float(latest_prices_twd.get(dca_sym, 0.0))
        if dca_raw > 0.0:
            # Estimate shares accounting for slippage + NT$1 flat fee
            exec_px_est = round(dca_raw * 1.0005, 2)
            dca_shares = int(math.floor(max(0.0, dca_pending - 1.0) / exec_px_est))
            if dca_shares >= 1:
                exec_px, comm, tax, fee = calc_yuanta_tw_friction(
                    dca_sym, "BUY", dca_shares, dca_raw, commission_discount, is_dca_promo=True
                )
                cost = round(dca_shares * exec_px + fee, 2)
                if cost <= dca_pending + 1e-6:
                    dca_pending = round(dca_pending - cost, 2)
                    last_dca_month = active_period_month
                    orders.append(
                        TwPlannedOrder(
                            action="BUY_DCA",
                            ticker=dca_sym,
                            shares=dca_shares,
                            raw_price_twd=dca_raw,
                            exec_price_twd=exec_px,
                            commission_twd=comm,
                            tax_twd=tax,
                            total_fee_twd=fee,
                            est_amount_twd=cost,
                            strategy_tag=TAG_CORE_DCA,
                            reason=f"每月定期定額 50% 核心被動買進 {dca_sym}（元大定期定額手續費 NT$1）",
                        )
                    )

    # 5. Active C2_v13 entry scan (unless scan already stopped for this month)
    cur_sweep_shares = int(state.sweep_shares)
    cur_sweep_ticker = state.sweep_ticker or sweep_sym
    cur_sweep_avg = float(state.sweep_avg_price_twd)
    sweep_raw_px = float(latest_prices_twd.get(cur_sweep_ticker, cur_sweep_avg)) if cur_sweep_ticker else 0.0

    # Total active capital pool = held stocks MV + settled cash + parked short-bond ETF MV
    held_mv = sum(p.shares * float(latest_prices_twd.get(s, p.avg_price_twd)) for s, p in kept_positions.items())
    sweep_mv = cur_sweep_shares * sweep_raw_px if (cur_sweep_shares > 0 and sweep_raw_px > 0) else 0.0
    total_active_equity = held_mv + projected_cash + sweep_mv

    new_buys: List[Tuple[str, float, QuantCheckResult]] = []
    if not period_scan_stopped and regime_state.risk_multiplier > 0.0:
        cands: List[Tuple[float, str, QuantCheckResult]] = []
        for sym in active_watchlist:
            ns = normalize_tw_ticker(sym)
            if ns in kept_positions:
                continue
            ok, q = _passes_entry(ns)
            if ok and q is not None and float(latest_prices_twd.get(ns, 0.0)) > 0.0:
                cands.append((float(q.quant_score), ns, q))
        cands.sort(key=lambda x: x[0], reverse=True)

        max_budget_twd = total_active_equity * float(regime_state.risk_multiplier)
        avail_equity_budget = max(0.0, max_budget_twd - held_mv)
        avail_funding = projected_cash + sweep_mv

        for _, sym, q in cands:
            if avail_equity_budget < 1000.0 or avail_funding < 1000.0:
                break
            ewma_v = float(q.ewma_volatility or 0.0)
            w = min(float(max_single_weight), float(target_vol) / ewma_v) if ewma_v > 1e-6 else float(max_single_weight)
            target_twd = min(total_active_equity * w, avail_equity_budget, avail_funding)
            if target_twd >= 1000.0:
                new_buys.append((sym, target_twd, q))
                avail_equity_budget -= target_twd
                avail_funding -= target_twd

    # Liquidate short-bond sweep if needed to fund new active buys
    needed_cash_for_buys = sum(amt for _, amt, _ in new_buys)
    if needed_cash_for_buys > projected_cash + 1.0 and cur_sweep_shares > 0 and sweep_raw_px > 0 and cur_sweep_ticker:
        shortfall = needed_cash_for_buys - projected_cash
        sell_sh = min(cur_sweep_shares, int(math.ceil(shortfall / (sweep_raw_px * 0.998))))
        if sell_sh > 0:
            exec_px, comm, tax, fee = calc_yuanta_tw_friction(cur_sweep_ticker, "SELL", sell_sh, sweep_raw_px, commission_discount)
            proceeds = round(sell_sh * exec_px - fee, 2)
            projected_cash += proceeds
            cur_sweep_shares -= sell_sh
            orders.append(
                TwPlannedOrder(
                    action="SELL_SWEEP",
                    ticker=cur_sweep_ticker,
                    shares=sell_sh,
                    raw_price_twd=sweep_raw_px,
                    exec_price_twd=exec_px,
                    commission_twd=comm,
                    tax_twd=tax,
                    total_fee_twd=fee,
                    est_amount_twd=proceeds,
                    strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                    reason=f"調度短債停泊資金以買進 C2_v13 過關股（{cur_sweep_ticker} 免證交稅）",
                )
            )

    # Execute new active buys (integer odd-lot / round-lot shares)
    for sym, target_twd, q in new_buys:
        raw_px = float(latest_prices_twd.get(sym, 0.0))
        if raw_px <= 0.0:
            continue
        spend_cap = min(target_twd, projected_cash)
        est_px = round(raw_px * 1.001, 2)
        est_shares = int(math.floor((spend_cap * 0.9985) / est_px))
        if est_shares < 1:
            continue
        exec_px, comm, tax, fee = calc_yuanta_tw_friction(sym, "BUY", est_shares, raw_px, commission_discount)
        cost = round(est_shares * exec_px + fee, 2)
        while est_shares > 1 and cost > projected_cash:
            est_shares -= 1
            exec_px, comm, tax, fee = calc_yuanta_tw_friction(sym, "BUY", est_shares, raw_px, commission_discount)
            cost = round(est_shares * exec_px + fee, 2)
        if est_shares >= 1 and cost <= projected_cash + 1e-6:
            projected_cash = round(projected_cash - cost, 2)
            kept_positions[sym] = TwPaperPosition(
                ticker=sym,
                entry_date=run_iso,
                shares=est_shares,
                avg_price_twd=exec_px,
                period_month=active_period_month,
            )
            orders.append(
                TwPlannedOrder(
                    action="BUY_NEW",
                    ticker=sym,
                    shares=est_shares,
                    raw_price_twd=raw_px,
                    exec_price_twd=exec_px,
                    commission_twd=comm,
                    tax_twd=tax,
                    total_fee_twd=fee,
                    est_amount_twd=cost,
                    strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                    reason=f"通過 C2_v13 7大關進場（量化分 {q.quant_score:.1f}，波動 {q.ewma_volatility:.1%}）",
                    quant_score=q.quant_score,
                )
            )

    # 6. Stop monthly scan once active holdings >= min_holdings_to_stop OR regime == BEAR
    if len(kept_positions) >= int(min_holdings_to_stop) or regime_state.risk_multiplier <= 0.0:
        period_scan_stopped = True

    # 7. Sweep idle active cash into 00864B.TWO when stopped (holdings >= 2 or BEAR)
    if period_scan_stopped and sweep_sym and projected_cash >= 1000.0:
        sw_raw = float(latest_prices_twd.get(sweep_sym, 0.0))
        if sw_raw > 0.0:
            est_px = round(sw_raw * 1.0005, 2)
            sw_sh = int(math.floor((projected_cash * 0.999) / est_px))
            if sw_sh >= 1:
                exec_px, comm, tax, fee = calc_yuanta_tw_friction(sweep_sym, "BUY", sw_sh, sw_raw, commission_discount)
                cost = round(sw_sh * exec_px + fee, 2)
                while sw_sh > 1 and cost > projected_cash:
                    sw_sh -= 1
                    exec_px, comm, tax, fee = calc_yuanta_tw_friction(sweep_sym, "BUY", sw_sh, sw_raw, commission_discount)
                    cost = round(sw_sh * exec_px + fee, 2)
                if sw_sh >= 1 and cost <= projected_cash + 1e-6:
                    projected_cash = round(projected_cash - cost, 2)
                    new_total_sh = cur_sweep_shares + sw_sh
                    cur_sweep_avg = (
                        round((cur_sweep_shares * cur_sweep_avg + sw_sh * exec_px) / new_total_sh, 2)
                        if new_total_sh > 0
                        else exec_px
                    )
                    cur_sweep_shares = new_total_sh
                    cur_sweep_ticker = sweep_sym
                    orders.append(
                        TwPlannedOrder(
                            action="BUY_SWEEP",
                            ticker=sweep_sym,
                            shares=sw_sh,
                            raw_price_twd=sw_raw,
                            exec_price_twd=exec_px,
                            commission_twd=comm,
                            tax_twd=tax,
                            total_fee_twd=fee,
                            est_amount_twd=cost,
                            strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                            reason=f"閒置主動現金停泊短債 ETF ({sweep_sym}，免證交稅)",
                        )
                    )

    next_state = TwPaperState(
        current_period_month=active_period_month,
        period_payday_deposited=period_payday_deposited,
        period_scan_stopped=period_scan_stopped,
        settled_cash_twd=round(projected_cash, 2),
        last_dca_executed_month=last_dca_month,
        dca_pending_cash_twd=round(dca_pending, 2),
        sweep_ticker=(cur_sweep_ticker if cur_sweep_shares > 0 else None),
        sweep_shares=cur_sweep_shares,
        sweep_avg_price_twd=(cur_sweep_avg if cur_sweep_shares > 0 else 0.0),
        positions=kept_positions,
    )

    return TwRebalancePlan(
        run_date=run_iso,
        regime_state=regime_state,
        dca_fresh_deposit_twd=dca_fresh,
        active_fresh_deposit_twd=active_fresh,
        active_budget_twd=round(total_active_equity, 2),
        orders=orders,
        notes=notes,
        next_state=next_state,
    )


def record_tw_plan_to_ledger(
    plan: TwRebalancePlan,
    ledger_path: Path = TW_PAPER_LEDGER_PATH,
    state_path: Path = DEFAULT_TW_STATE_PATH,
) -> TwPaperState:
    """Persist planned TW paper fills into `data/tw_paper_ledger.json` & save state."""
    run_iso = plan.run_date
    if plan.dca_fresh_deposit_twd > 0.0:
        add_ledger_event(
            HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=run_iso,
                event_type="DEPOSIT",
                currency="TWD",
                cash_amount=plan.dca_fresh_deposit_twd,
                fx_rate_to_twd=1.0,
                strategy_tag=TAG_CORE_DCA,
                note=f"台股模擬每月發薪日核心被動 DCA 入金 (NT${plan.dca_fresh_deposit_twd:,.0f})",
            ),
            ledger_path=ledger_path,
        )
    if plan.active_fresh_deposit_twd > 0.0:
        add_ledger_event(
            HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=run_iso,
                event_type="DEPOSIT",
                currency="TWD",
                cash_amount=plan.active_fresh_deposit_twd,
                fx_rate_to_twd=1.0,
                strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                note=f"台股模擬每月發薪日主動 C2_v13 入金 (NT${plan.active_fresh_deposit_twd:,.0f})",
            ),
            ledger_path=ledger_path,
        )

    for o in plan.orders:
        if o.action == "HOLD_ROLLOVER":
            continue
        ev_type = "SELL" if o.action in ("SELL_EXIT", "SELL_SWEEP") else "BUY"
        name = lookup_ticker_name(o.ticker, "TW") or o.ticker
        add_ledger_event(
            HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=run_iso,
                event_type=ev_type,
                ticker=o.ticker,
                name=name,
                market="TW",
                currency="TWD",
                shares=float(o.shares),
                price=float(o.exec_price_twd),
                fee=float(o.commission_twd),
                tax=float(o.tax_twd),
                fx_rate_to_twd=1.0,
                strategy_tag=o.strategy_tag,
                note=f"台股元大費率自動模擬｜{o.reason}（手續費 NT${o.commission_twd:.0f} / 稅 NT${o.tax_twd:.0f}）",
            ),
            ledger_path=ledger_path,
        )

    save_tw_state(plan.next_state, state_path)
    return plan.next_state


def _fetch_unadjusted_today_open_prices(tickers: Sequence[str], run_iso: str) -> Tuple[bool, Dict[str, float]]:
    """Verify TWSE is open on `run_iso` via 0050.TW and return unadjusted live Open prices.

    Returns (is_twse_open_today, {normalized_ticker: unadjusted_open_twd}).
    """
    import pandas as pd
    import yfinance as yf

    norm_list = list(dict.fromkeys([normalize_tw_ticker(t) for t in tickers if t] + ["0050.TW"]))
    try:
        df = yf.download(norm_list, period="5d", auto_adjust=False, progress=False, group_by="ticker")
    except Exception:
        return False, {}
    if df is None or df.empty:
        return False, {}

    open_map: Dict[str, float] = {}
    is_open = False
    for sym in norm_list:
        try:
            sub = df[sym] if isinstance(df.columns, pd.MultiIndex) and sym in df.columns.get_level_values(0) else df
            if sub is None or sub.empty or "Open" not in sub.columns:
                continue
            sub = sub.dropna(subset=["Open"])
            if sub.empty:
                continue
            idx_dates = pd.to_datetime(sub.index).strftime("%Y-%m-%d")
            matches = sub[idx_dates == run_iso]
            if not matches.empty:
                op = float(matches["Open"].iloc[-1])
                if op > 0.0:
                    open_map[sym] = op
                    if sym == "0050.TW":
                        is_open = True
            else:
                # Keep latest unadjusted close as fallback for held positions if a single stock had delayed bar
                cl = float(sub["Close"].iloc[-1]) if "Close" in sub.columns else float(sub["Open"].iloc[-1])
                if cl > 0.0:
                    open_map[sym] = cl
        except Exception:
            continue
    return is_open, open_map


def fetch_tw_live_inputs(
    tickers: Sequence[str],
    run_date: date,
    unadj_open_map: Optional[Dict[str, float]] = None,
) -> Tuple[List[QuantCheckResult], Dict[str, float], MarketRegimeState]:
    """Fetch TW benchmark (0050.TW) regime & latest TW stock histories for C2_v13 evaluation.

    At 09:30 Taipei intraday execution:
      - Signals & regime strictly use completed prior trading days (`p.date < run_iso`) to avoid
        unclosed intraday bar distortion (matching T0 close signal -> T0+1 open execution).
      - Fill prices use today's unadjusted live Open (`unadj_open_map`) to match Tab 3's
        unadjusted close accounting basis cleanly.
    """
    run_iso = run_date.isoformat()
    bm_bundle = fetch_tw_stock(ticker="0050.TW", lookback_days=420, fetch_news=False, use_cache=False)
    bm_closed_pts = [p for p in bm_bundle.prices if p.date < run_iso] or bm_bundle.prices
    regime_state = classify_market_regime(
        benchmark_prices=bm_closed_pts,
        market="TW",
        benchmark_ticker="0050.TW",
        as_of_date=bm_closed_pts[-1].date if bm_closed_pts else run_iso,
    )

    latest_prices: Dict[str, float] = dict(unadj_open_map or {})
    if "0050.TW" not in latest_prices and bm_bundle.prices:
        latest_prices["0050.TW"] = float(bm_bundle.prices[-1].close)

    bundles = []
    for sym in tickers:
        ns = normalize_tw_ticker(sym)
        try:
            b = fetch_tw_stock(ticker=ns, lookback_days=420, fetch_news=False, use_cache=False)
            if b.prices:
                if ns not in latest_prices:
                    latest_prices[ns] = float(b.prices[-1].close)
                closed_pts = [p for p in b.prices if p.date < run_iso] or b.prices
                if len(closed_pts) >= 60 and not is_tw_etf(ns):
                    bundles.append(b.model_copy(update={"prices": closed_pts}))
        except Exception:
            continue

    qcfg = QuantConfig(
        asset_mode="STOCK",
        significance_level=0.10,
        target_annual_vol=0.13,
        max_single_weight=0.25,
        max_vol_normalized_drawdown=1.25,
        use_dynamic_rf=True,
        enforce_liquidity_guard=True,
        enforce_fdr=False,
    )
    quant_results = evaluate_batch(bundles, config=qcfg, market_regime=regime_state.regime) if bundles else []
    return quant_results, latest_prices, regime_state


def format_tw_paper_summary_md(plan: TwRebalancePlan, mode_lbl: str) -> str:
    """Format a clean Markdown summary for GitHub Actions Job Summary."""
    lines = [
        f"## 🇹🇼 台股自動模擬交易日報 ({plan.run_date})",
        "",
        f"- **執行模式**：`{mode_lbl}`",
        f"- **大盤體制 (`0050.TW`)**：`{plan.regime_state.regime}`（風險預算 `{plan.regime_state.risk_multiplier * 100:.0f}%`）",
        f"- **結算後主動現金**：`NT${plan.next_state.settled_cash_twd:,.0f}` ｜ **主動持股**：`{len(plan.next_state.positions)}` 檔 ｜ **短債停泊 (`00864B`)**：`{plan.next_state.sweep_shares:,d}` 股",
        "",
    ]
    if plan.notes:
        for n in plan.notes:
            lines.append(f"> {n}")
        lines.append("")

    if not plan.orders:
        lines.append("本日無買賣／續抱動作（靜音不推播 Telegram）。")
    else:
        lines.extend(
            [
                "| 動作 | 代號 | 股數 | 模擬成交價 | 總金額 (TWD) | 手續費 / 稅 | 策略分組 | 說明 |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for o in plan.orders:
            lines.append(
                f"| `{o.action}` | `{o.ticker}` | {o.shares:,d} | NT${o.exec_price_twd:,.2f} | "
                f"NT${o.est_amount_twd:,.0f} | {o.commission_twd:.0f} / {o.tax_twd:.0f} | {o.strategy_tag} | {o.reason} |"
            )
    return "\n".join(lines) + "\n"


def send_tw_paper_telegram_alert(plan: TwRebalancePlan) -> bool:
    """Send concise Telegram notification ONLY when actual orders or payday deposits occurred."""
    has_activity = bool(plan.orders) or plan.dca_fresh_deposit_twd > 0.0 or plan.active_fresh_deposit_twd > 0.0
    if not has_activity:
        return False

    from config import settings
    import httpx

    bot_token = (settings.TELEGRAM_BOT_TOKEN or os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (settings.TELEGRAM_CHAT_ID or os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not bot_token or not chat_id:
        return False

    lines = [
        f"🇹🇼 【台股模擬交易成交通知】({plan.run_date})",
        f"大盤體制 (0050.TW)：{plan.regime_state.regime}（風險預算 {plan.regime_state.risk_multiplier * 100:.0f}%）",
        "",
    ]
    if plan.dca_fresh_deposit_twd > 0.0 or plan.active_fresh_deposit_twd > 0.0:
        lines.append(
            f"💰 發薪日入金：核心 0050 NT${plan.dca_fresh_deposit_twd:,.0f} ＋ 主動 C2_v13 NT${plan.active_fresh_deposit_twd:,.0f}"
        )
    for o in plan.orders:
        icon = {"BUY_DCA": "🟢", "BUY_NEW": "🟢", "BUY_SWEEP": "💵", "SELL_EXIT": "🔴", "SELL_SWEEP": "💵", "HOLD_ROLLOVER": "🔄"}.get(
            o.action, "•"
        )
        lines.append(
            f"{icon} [{o.action}] {o.ticker} {o.shares:,d}股 @ NT${o.exec_price_twd:,.2f} "
            f"(NT${o.est_amount_twd:,.0f}｜費{o.commission_twd:.0f}/稅{o.tax_twd:.0f})"
        )
    lines.extend(
        [
            "",
            f"📊 結算：主動現金 NT${plan.next_state.settled_cash_twd:,.0f}｜持股 {len(plan.next_state.positions)} 檔｜00864B {plan.next_state.sweep_shares:,d} 股",
        ]
    )

    payload: Dict[str, object] = {
        "chat_id": chat_id,
        "text": "\n".join(lines),
        "disable_web_page_preview": True,
    }
    app_url = (settings.APP_PUBLIC_URL or os.getenv("APP_PUBLIC_URL") or "").strip().rstrip("/")
    if app_url:
        payload["reply_markup"] = {
            "inline_keyboard": [[{"text": "📊 開啟系統查看台股模擬帳本", "url": app_url}]]
        }

    try:
        resp = httpx.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json=payload,
            timeout=15.0,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        print(f"⚠️ Telegram 推播失敗（不影響模擬帳本存檔）：{exc}")
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Taiwan Stock Automated Paper Trading Rebalancer (Yuanta Fees)")
    parser.add_argument("--execute", action="store_true", help="執行模擬成交並寫入 data/tw_paper_ledger.json（預設 Dry-Run）")
    parser.add_argument("--notify", action="store_true", help="有實際交易／續抱／入金時推播 Telegram 通知（無動作日自動靜音）")
    parser.add_argument("--monthly-twd", type=float, default=50000.0, help="每月模擬總預算（預設 NT$50,000）")
    parser.add_argument("--dca-split-ratio", type=float, default=0.50, help="核心被動 DCA 比例（預設 0.50）")
    parser.add_argument("--dca-ticker", default="0050.TW", help="核心被動 DCA 標的（預設 0050.TW）")
    parser.add_argument("--cash-sweep-ticker", default="00864B.TWO", help="短債停泊標的（預設 00864B.TWO）")
    parser.add_argument("--commission-discount", type=float, default=0.60, help="券商電子下單折數（預設元大 0.60 = 6折）")
    parser.add_argument("--payday", type=int, default=5, help="每月發薪日 T0（預設 5 號）")
    parser.add_argument("--no-composite-gate", action="store_true", help="停用 0 額度綜合分數門檻（預設啟用 >= 65.0）")
    parser.add_argument("--composite-threshold", type=float, default=65.0, help="0 額度綜合分數門檻（預設 65.0）")
    parser.add_argument("--force-payday", action="store_true", help="強制視為本月發薪日（適合首次啟動測試）")
    parser.add_argument("--as-of", default=None, help="指定執行日期 YYYY-MM-DD（預設今天）")
    args = parser.parse_args(argv)

    run_dt = date.fromisoformat(args.as_of) if args.as_of else date.today()
    run_iso = run_dt.isoformat()

    # Trading-day guard #1: block Saturday / Sunday
    if run_dt.weekday() >= 5:
        msg = f"⏸️ 本日 ({run_iso}) 為週末休市日，略過台股模擬交易。"
        print(msg)
        summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write(f"## 🇹🇼 台股自動模擬交易日報 ({run_iso})\n\n{msg}\n")
        return 0

    state = load_tw_state(DEFAULT_TW_STATE_PATH)
    wl = load_tw_watchlist(DEFAULT_TW_WATCHLIST_PATH)
    need_fetch = list(dict.fromkeys(wl + list(state.positions.keys()) + [args.dca_ticker, args.cash_sweep_ticker]))

    # Trading-day guard #2: verify TWSE is actually open today via 0050.TW live unadjusted bar
    is_twse_open, unadj_open_map = _fetch_unadjusted_today_open_prices(need_fetch, run_iso)
    if not is_twse_open:
        msg = f"⏸️ 本日 ({run_iso}) 台股休市（0050.TW 無當日開盤報價），略過模擬交易。"
        print(msg)
        summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write(f"## 🇹🇼 台股自動模擬交易日報 ({run_iso})\n\n{msg}\n")
        return 0

    quant_results, latest_prices, regime_state = fetch_tw_live_inputs(need_fetch, run_dt, unadj_open_map=unadj_open_map)

    if not args.no_composite_gate:
        from services.fundamental_fetcher import (
            compute_deterministic_composite_score,
            fetch_point_in_time_fundamentals,
        )

        gated_q: List[QuantCheckResult] = []
        for qr in quant_results:
            if qr.is_statistically_submartingale and float(qr.quant_score) >= 60.0:
                try:
                    b_live = fetch_tw_stock(ticker=qr.ticker, lookback_days=365, fetch_news=False, use_cache=True)
                    pit_f = fetch_point_in_time_fundamentals(
                        ticker=qr.ticker,
                        market="TW",
                        eval_date=run_iso,
                        prices_df=b_live.prices,
                    )
                except Exception:
                    pit_f = None
                c_res = compute_deterministic_composite_score(
                    quant_score=float(qr.quant_score),
                    fundamentals=pit_f,
                    threshold=float(args.composite_threshold),
                )
                if not c_res.passed_threshold:
                    qr = qr.model_copy(
                        update={
                            "is_statistically_submartingale": False,
                            "target_vol_weight": 0.0,
                            "rejection_reasons": list(qr.rejection_reasons)
                            + [f"0 額度綜合分數未達門檻 ({c_res.composite_score:.1f} < {c_res.threshold:.0f})"],
                        }
                    )
            gated_q.append(qr)
        quant_results = gated_q
    plan = build_tw_paper_rebalance_plan(
        run_date=run_dt,
        state=state,
        active_watchlist=wl,
        quant_results=quant_results,
        latest_prices_twd=latest_prices,
        regime_state=regime_state,
        monthly_budget_twd=float(args.monthly_twd),
        dca_split_ratio=float(args.dca_split_ratio),
        dca_ticker=args.dca_ticker,
        cash_sweep_ticker=args.cash_sweep_ticker,
        payday_day=int(args.payday),
        commission_discount=float(args.commission_discount),
        force_payday=bool(args.force_payday),
    )

    mode_lbl = "EXECUTE (寫入台股模擬帳本)" if args.execute else "DRY-RUN (僅預覽)"
    print(f"\n=== 台股自動模擬交易再平衡計畫 | {mode_lbl} | {plan.run_date} ===")
    print(f"大盤體制 (0050.TW): {plan.regime_state.regime} (風險預算 {plan.regime_state.risk_multiplier*100:.0f}%)")
    for n in plan.notes:
        print(f"  * {n}")
    if not plan.orders:
        print("  （本日無須執行任何買賣動作）")
    else:
        for o in plan.orders:
            print(
                f"  [{o.action:13s}] {o.ticker:10s} | {o.shares:5d} 股 @ NT${o.exec_price_twd:7.2f} "
                f"| 金額 NT${o.est_amount_twd:9,.0f} (手續費 {o.commission_twd:.0f} / 稅 {o.tax_twd:.0f}) | {o.strategy_tag} | {o.reason}"
            )

    if args.execute:
        updated = record_tw_plan_to_ledger(plan, TW_PAPER_LEDGER_PATH, DEFAULT_TW_STATE_PATH)
        ev_cnt = len(load_ledger(TW_PAPER_LEDGER_PATH))
        print(
            f"\n✅ 已寫入 `{TW_PAPER_LEDGER_PATH.name}`（累計 {ev_cnt} 筆紀錄）｜"
            f"主動剩餘現金 NT${updated.settled_cash_twd:,.0f}｜持倉 {len(updated.positions)} 檔｜短債 {updated.sweep_shares} 股"
        )

    summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write(format_tw_paper_summary_md(plan, mode_lbl))
        except Exception as exc:
            print(f"⚠️ 寫入 GITHUB_STEP_SUMMARY 失敗：{exc}")

    if args.notify:
        sent = send_tw_paper_telegram_alert(plan)
        if sent:
            print("📨 已發送台股模擬交易 Telegram 通知。")
        elif not plan.orders and plan.dca_fresh_deposit_twd <= 0 and plan.active_fresh_deposit_twd <= 0:
            print("🔕 本日無交易動作，略過 Telegram 推播。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
