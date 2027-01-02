"""IBKR Paper Trading Monthly/Daily Automated Rebalance Script.

Implements the user's exact Submartingale SOP on IBKR Paper accounts ONLY:
1. Monthly 1st (or first run of a new month): check if active watchlist is still GREEN
   in `data/reports/top100_discovery_latest.json`; if not, rotate to the #1 GREEN portfolio.
2. Monthly 5th (T0 payday) + Daily Top-Up Safety Valve:
   - Credit fresh monthly budget (default NT$50,000 converted to USD via live FX) + compound
     realized profits from closed trades.
   - Scan active watchlist for `passed 7 gates AND quant_score >= 60 + market regime filter`.
   - Allocate with `max_single_weight = 25%` and EWMA vol-target sizing.
   - If T0 ends with 0–1 active holdings, keep scanning on subsequent trading days until
     `>= 2` active holdings are established, then stop scanning for the rest of the period.
3. Holding Period (H = 21 trading days) & Next-Period Rollover:
   - When a position reaches 21 trading days OR on the next period's T0 (5th):
     - If still in active watchlist AND still passes `7 gates + quant_score >= 60 + regime`:
       HOLD / ROLLOVER (zero friction, starts fresh 21-day cycle).
     - Otherwise: SELL and roll settled proceeds into next period's compounding budget.
4. Auto-sync every executed DEPOSIT / BUY / SELL into `data/paper_ledger.json` so Tab 3's
   `🧪 模擬交易投資績效（Paper Trading）` sub-tab automatically renders full TWR / XIRR / MDD analytics.

HARD SAFETY LOCKS:
- Only connects to IBKR Paper ports (`7497` TWS Paper / `4002` IB Gateway Paper).
- Verifies account ID starts with `"DU"` (aborts immediately if a Live `"U"` account is detected).
- Defaults to `--dry-run` preview mode; requires `--execute` to place orders and update ledgers.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BASE_DIR
from engines.quant_filter import QuantConfig, evaluate_batch
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, MarketRegimeState, classify_market_regime
from models.schemas import HistoricalLedgerEvent, QuantCheckResult
from services.fx_fetcher import get_fx_rate_to_twd
from services.portfolio_store import PAPER_LEDGER_PATH, add_ledger_event, generate_event_id, load_ledger
from services.us_fetcher import fetch_us_stock

ALLOWED_PAPER_PORTS: Tuple[int, ...] = (7497, 4002)
DEFAULT_TOP100_REPORT_PATH = BASE_DIR / "data" / "reports" / "top100_discovery_latest.json"
DEFAULT_WATCHLIST_PATH = BASE_DIR / "configs" / "us_top50_watchlist.txt"
DEFAULT_STATE_PATH = BASE_DIR / "data" / "paper_rebalance_state.json"

ActionType = Literal["SELL_EXIT", "HOLD_ROLLOVER", "BUY_NEW", "BUY_DCA", "BUY_SWEEP", "SELL_SWEEP"]

TAG_CORE_DCA = "核心被動 DCA"
TAG_ACTIVE_SUBMARTINGALE = "主動下鞅策略"


@dataclass
class PaperPositionState:
    ticker: str
    entry_date: str
    shares: float
    avg_price: float
    period_month: str


@dataclass
class PaperRebalanceState:
    last_watchlist_review_month: Optional[str] = None
    current_period_month: Optional[str] = None
    period_payday_deposited: bool = False
    period_scan_stopped: bool = False
    settled_cash_usd: float = 0.0
    last_dca_executed_month: Optional[str] = None
    dca_pending_cash_usd: float = 0.0
    sweep_ticker: Optional[str] = None
    sweep_shares: float = 0.0
    sweep_avg_price: float = 0.0
    positions: Dict[str, PaperPositionState] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_watchlist_review_month": self.last_watchlist_review_month,
            "current_period_month": self.current_period_month,
            "period_payday_deposited": self.period_payday_deposited,
            "period_scan_stopped": self.period_scan_stopped,
            "settled_cash_usd": round(float(self.settled_cash_usd), 4),
            "last_dca_executed_month": self.last_dca_executed_month,
            "dca_pending_cash_usd": round(float(self.dca_pending_cash_usd), 4),
            "sweep_ticker": self.sweep_ticker,
            "sweep_shares": round(float(self.sweep_shares), 6),
            "sweep_avg_price": round(float(self.sweep_avg_price), 4),
            "positions": {k: asdict(v) for k, v in self.positions.items()},
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PaperRebalanceState":
        raw_pos = payload.get("positions") or {}
        positions: Dict[str, PaperPositionState] = {}
        for sym, item in raw_pos.items():
            if not isinstance(item, dict):
                continue
            positions[str(sym).upper()] = PaperPositionState(
                ticker=str(item.get("ticker") or sym).upper(),
                entry_date=str(item["entry_date"]),
                shares=float(item["shares"]),
                avg_price=float(item["avg_price"]),
                period_month=str(item.get("period_month") or item["entry_date"][:7]),
            )
        return cls(
            last_watchlist_review_month=payload.get("last_watchlist_review_month"),
            current_period_month=payload.get("current_period_month"),
            period_payday_deposited=bool(payload.get("period_payday_deposited", False)),
            period_scan_stopped=bool(payload.get("period_scan_stopped", False)),
            settled_cash_usd=float(payload.get("settled_cash_usd", 0.0)),
            last_dca_executed_month=payload.get("last_dca_executed_month"),
            dca_pending_cash_usd=float(payload.get("dca_pending_cash_usd", 0.0)),
            sweep_ticker=payload.get("sweep_ticker"),
            sweep_shares=float(payload.get("sweep_shares", 0.0)),
            sweep_avg_price=float(payload.get("sweep_avg_price", 0.0)),
            positions=positions,
        )


@dataclass
class PlannedOrder:
    action: ActionType
    ticker: str
    shares: float
    est_price_usd: float
    est_notional_usd: float
    reason: str
    quant_score: Optional[float] = None
    strategy_tag: str = TAG_ACTIVE_SUBMARTINGALE


@dataclass
class RebalancePlan:
    run_date: str
    period_month: str
    regime: str
    risk_multiplier: float
    fx_rate_usd_to_twd: float
    watchlist_review_action: str
    active_watchlist: List[str]
    fresh_deposit_twd: float
    fresh_deposit_usd: float
    compounded_cash_before_usd: float
    total_equity_usd: float
    orders: List[PlannedOrder]
    scan_stopped_after: bool
    dca_fresh_deposit_twd: float = 0.0
    dca_fresh_deposit_usd: float = 0.0
    notes: List[str] = field(default_factory=list)


def assert_paper_account_safe(port: int, account_id: str) -> None:
    """Hard safety lock: block any non-Paper port or Live account ID (must start with 'DU')."""
    if int(port) not in ALLOWED_PAPER_PORTS:
        raise RuntimeError(
            f"安全鎖攔截：Port {port} 不是 IBKR Paper 模擬交易專用埠（僅允許 {ALLOWED_PAPER_PORTS}），已強制中止！"
        )
    cleaned_acc = (account_id or "").strip().upper()
    if not cleaned_acc or not cleaned_acc.startswith("DU"):
        raise RuntimeError(
            f"安全鎖攔截：偵測到非模擬交易帳號 `{account_id}`（IBKR Paper 帳號必須以 `DU` 開頭），已強制中止以防誤觸實盤！"
        )


def load_watchlist_tickers(
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    us_only: bool = True,
) -> List[str]:
    if not watchlist_path.exists():
        return []
    tickers: List[str] = []
    for line in watchlist_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        sym = cleaned.split()[0].upper()
        if us_only and (sym.endswith(".TW") or sym.endswith(".TWO") or sym[0].isdigit()):
            continue
        if sym not in tickers:
            tickers.append(sym)
    return tickers


def save_watchlist_tickers(
    tickers: Sequence[str],
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    source_note: str = "IBKR Paper 每月初一自動汰弱擇強",
) -> None:
    header = [
        "# 每日週一至週五自動掃描觀察清單（每行一檔，# 開頭為註解）",
        f"# 最後更新時間：{datetime.now().strftime('%Y-%m-%d %H:%M')} (US)",
        f"# 更新來源：{source_note}",
        "",
    ]
    body = [str(t).strip().upper() for t in tickers if str(t).strip()]
    watchlist_path.parent.mkdir(parents=True, exist_ok=True)
    watchlist_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def load_rebalance_state(state_path: Path = DEFAULT_STATE_PATH) -> PaperRebalanceState:
    if not state_path.exists():
        return PaperRebalanceState()
    raw = state_path.read_text(encoding="utf-8").strip()
    if not raw:
        return PaperRebalanceState()
    return PaperRebalanceState.from_dict(json.loads(raw))


def save_rebalance_state(state: PaperRebalanceState, state_path: Path = DEFAULT_STATE_PATH) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def check_watchlist_health_and_rotation(
    current_watchlist: Sequence[str],
    top100_report_path: Path = DEFAULT_TOP100_REPORT_PATH,
    market: str = "US",
) -> Tuple[str, List[str]]:
    """Verify if active watchlist is still GREEN in latest Top-100 report; else propose #1 GREEN portfolio."""
    cur_clean = [t.strip().upper() for t in current_watchlist if t.strip()]
    cur_set = set(cur_clean)
    if not top100_report_path.exists():
        return "NO_REPORT_KEEP_CURRENT", cur_clean

    try:
        payload = json.loads(top100_report_path.read_text(encoding="utf-8"))
        top_portfolios = payload.get("markets", {}).get(market, {}).get("top_portfolios", [])
    except Exception:
        return "REPORT_PARSE_ERROR_KEEP_CURRENT", cur_clean

    green_portfolios = [
        p for p in top_portfolios if str(p.get("status", "")).upper() == "GREEN" and p.get("tickers")
    ]
    yellow_a_portfolios = [
        p
        for p in top_portfolios
        if str(p.get("status", "")).upper() == "YELLOW"
        and str(p.get("yellow_subtype", "")).upper() == "YELLOW_A"
        and p.get("tickers")
    ]
    healthy_portfolios = green_portfolios or yellow_a_portfolios
    if not healthy_portfolios:
        return "NO_GREEN_FOUND_KEEP_CURRENT", cur_clean

    for p in healthy_portfolios:
        p_set = {str(t).strip().upper() for t in p["tickers"]}
        if p_set == cur_set:
            return ("KEEP_STILL_GREEN" if p in green_portfolios else "KEEP_STILL_YELLOW_A"), cur_clean

    best_healthy = [str(t).strip().upper() for t in healthy_portfolios[0]["tickers"]]
    return (
        ("ROTATED_TO_BEST_GREEN" if green_portfolios else "ROTATED_TO_BEST_YELLOW_A"),
        best_healthy,
    )


def count_trading_days_between(start_iso: str, end_iso: str) -> int:
    """Count weekday trading sessions elapsed between entry_date and run_date."""
    start_dt = date.fromisoformat(start_iso)
    end_dt = date.fromisoformat(end_iso)
    if end_dt <= start_dt:
        return 0
    return int(np.busday_count(start_dt.isoformat(), end_dt.isoformat()))


def build_paper_rebalance_plan(
    run_date: date,
    state: PaperRebalanceState,
    active_watchlist: Sequence[str],
    quant_results: Sequence[QuantCheckResult],
    latest_prices_usd: Dict[str, float],
    regime_state: MarketRegimeState,
    fx_rate_usd_to_twd: float,
    monthly_budget_twd: float = 50000.0,
    payday_day: int = 5,
    holding_days: int = 21,
    min_quant_score: float = 60.0,
    max_single_weight: float = 0.25,
    target_vol: float = 0.13,
    min_holdings_to_stop: int = 2,
    compound_profits: bool = True,
    dca_split_ratio: float = 0.0,
    dca_ticker: str = "SPY",
    cash_sweep_ticker: Optional[str] = None,
    top100_report_path: Path = DEFAULT_TOP100_REPORT_PATH,
    watchlist_review_action_override: Optional[str] = None,
) -> RebalancePlan:
    """Pure, deterministic SOP planner (100% offline-testable without IB Gateway)."""
    run_iso = run_date.isoformat()
    month_str = run_iso[:7]
    notes: List[str] = []

    # 1. Monthly 1st watchlist review (triggers once per new YYYY-MM month)
    if watchlist_review_action_override is not None:
        wl_action = watchlist_review_action_override
        resolved_watchlist = [t.strip().upper() for t in active_watchlist if t.strip()]
    elif state.last_watchlist_review_month != month_str:
        wl_action, resolved_watchlist = check_watchlist_health_and_rotation(
            current_watchlist=active_watchlist,
            top100_report_path=top100_report_path,
            market="US",
        )
        if wl_action in ("ROTATED_TO_BEST_GREEN", "ROTATED_TO_BEST_YELLOW_A"):
            tier_lbl = "綠燈" if wl_action == "ROTATED_TO_BEST_GREEN" else "黃燈 A（風控顯著改善）"
            notes.append(f"每月初一觀察池健檢：原清單已退化，將汰弱擇強切換為最新最佳{tier_lbl}組合 ({', '.join(resolved_watchlist)})。")
        else:
            notes.append(f"每月初一觀察池健檢：{wl_action}（維持 {len(resolved_watchlist)} 檔觀察池）。")
    else:
        wl_action = "ALREADY_REVIEWED_THIS_MONTH"
        resolved_watchlist = [t.strip().upper() for t in active_watchlist if t.strip()]

    wl_set = set(resolved_watchlist)
    quant_by_ticker: Dict[str, QuantCheckResult] = {q.ticker.upper(): q for q in quant_results}

    def _passes_entry_gate(sym: str) -> Tuple[bool, Optional[QuantCheckResult]]:
        q = quant_by_ticker.get(sym.upper())
        if q is None:
            return False, None
        passed = bool(q.is_statistically_submartingale) and float(q.quant_score) >= min_quant_score
        if regime_state.risk_multiplier <= 0.0:
            passed = False
        return passed, q

    # 2. Check if we are in a new monthly T0 payday cycle (day >= payday_day)
    is_new_period_start = (run_date.day >= payday_day) and (state.current_period_month != month_str)
    active_period_month = month_str if (run_date.day >= payday_day) else (state.current_period_month or month_str)

    # 3. Evaluate existing positions for maturity (H >= 21 trading days) OR next-period T0 check
    orders: List[PlannedOrder] = []
    projected_cash_usd = float(state.settled_cash_usd)
    kept_positions: Dict[str, PaperPositionState] = {}
    est_sell_proceeds_usd = 0.0

    for sym, pos in sorted(state.positions.items()):
        if pos.shares <= 1e-8:
            continue
        days_held = count_trading_days_between(pos.entry_date, run_iso)
        is_matured = days_held >= holding_days
        is_next_t0_check = is_new_period_start and (pos.period_month != month_str)
        cur_px = float(latest_prices_usd.get(sym, pos.avg_price))

        if is_matured or is_next_t0_check:
            in_wl = sym in wl_set
            passed, q = _passes_entry_gate(sym)
            if in_wl and passed and q is not None:
                orders.append(
                    PlannedOrder(
                        action="HOLD_ROLLOVER",
                        ticker=sym,
                        shares=pos.shares,
                        est_price_usd=cur_px,
                        est_notional_usd=round(pos.shares * cur_px, 2),
                        reason=(
                            f"到期/T0 複檢通過（仍在觀察池、過 7 大關且量化分 {q.quant_score:.1f} >= {min_quant_score:.0f}），"
                            "無縫續抱（零摩擦、重啟 21 日持有期）"
                        ),
                        quant_score=(float(q.quant_score) if q else None),
                    )
                )
                kept_positions[sym] = PaperPositionState(
                    ticker=sym,
                    entry_date=run_iso,
                    shares=pos.shares,
                    avg_price=pos.avg_price,
                    period_month=active_period_month,
                )
            else:
                why_parts: List[str] = []
                if not in_wl:
                    why_parts.append("已移出最新觀察池")
                if regime_state.risk_multiplier <= 0.0:
                    why_parts.append(f"大盤進入 {regime_state.regime} 空頭防禦")
                elif q is None:
                    why_parts.append("查無量化檢定結果")
                elif not q.is_statistically_submartingale:
                    why_parts.append("未通過 7 大量化濾網")
                elif q.quant_score < min_quant_score:
                    why_parts.append(f"量化分 {q.quant_score:.1f} < {min_quant_score:.0f}")
                notional = round(pos.shares * cur_px, 2)
                est_sell_proceeds_usd += notional
                orders.append(
                    PlannedOrder(
                        action="SELL_EXIT",
                        ticker=sym,
                        shares=pos.shares,
                        est_price_usd=cur_px,
                        est_notional_usd=notional,
                        reason=f"持有 {days_held} 交易日到期／T0 複檢淘汰（{'、'.join(why_parts)}），送出賣單",
                        quant_score=(float(q.quant_score) if q else None),
                    )
                )
        else:
            kept_positions[sym] = pos

    if compound_profits:
        projected_cash_usd += est_sell_proceeds_usd
    else:
        # Non-compounding mode: only return original cost basis to deployable cash
        cost_basis_sold = sum(
            state.positions[o.ticker].shares * state.positions[o.ticker].avg_price
            for o in orders
            if o.action == "SELL_EXIT" and o.ticker in state.positions
        )
        projected_cash_usd += min(est_sell_proceeds_usd, cost_basis_sold)

    # 4. Credit monthly fresh payday budget on T0 (only once per period)
    # Supports dual-track split: e.g., 50% Core Passive DCA (SPY) + 50% Active Submartingale
    dca_ratio = max(0.0, min(1.0, float(dca_split_ratio)))
    dca_sym = str(dca_ticker or "SPY").strip().upper()
    fresh_deposit_twd = 0.0
    fresh_deposit_usd = 0.0
    dca_fresh_deposit_twd = 0.0
    dca_fresh_deposit_usd = 0.0
    if run_date.day >= payday_day and (is_new_period_start or not state.period_payday_deposited):
        total_twd = float(monthly_budget_twd)
        dca_fresh_deposit_twd = round(total_twd * dca_ratio, 2)
        fresh_deposit_twd = round(total_twd - dca_fresh_deposit_twd, 2)
        fx_safe = max(float(fx_rate_usd_to_twd), 1e-6)
        dca_fresh_deposit_usd = round(dca_fresh_deposit_twd / fx_safe, 2) if dca_fresh_deposit_twd > 0.0 else 0.0
        fresh_deposit_usd = round(fresh_deposit_twd / fx_safe, 2) if fresh_deposit_twd > 0.0 else 0.0
        projected_cash_usd += fresh_deposit_usd
        if dca_fresh_deposit_usd > 0.0:
            notes.append(
                f"本月發薪日 T0 雙軌入金（總預算 NT${total_twd:,.0f} @ {fx_rate_usd_to_twd:.4f}）："
                f"核心被動 DCA NT${dca_fresh_deposit_twd:,.0f} (US${dca_fresh_deposit_usd:,.2f}) ＋ "
                f"主動下鞅策略 NT${fresh_deposit_twd:,.0f} (US${fresh_deposit_usd:,.2f})，"
                f"主動策略合併前期結餘後可用現金 US${projected_cash_usd:,.2f}。"
            )
        else:
            notes.append(
                f"本月發薪日 T0 入金：NT${fresh_deposit_twd:,.0f}（匯率 {fx_rate_usd_to_twd:.4f} ≈ US${fresh_deposit_usd:,.2f}），"
                f"合併前期結餘與複利現金後可用現金 US${projected_cash_usd:,.2f}。"
            )

    # 4.5 Core Passive DCA order (buy SPY once per month on/after payday; retries if pending cash exists)
    dca_deployable_usd = round(float(state.dca_pending_cash_usd) + dca_fresh_deposit_usd, 2)
    if (
        run_date.day >= payday_day
        and dca_deployable_usd >= 20.0
        and state.last_dca_executed_month != active_period_month
    ):
        dca_px = float(latest_prices_usd.get(dca_sym, 0.0))
        if dca_px > 0.0:
            dca_shares = round(dca_deployable_usd / dca_px, 4)
            orders.append(
                PlannedOrder(
                    action="BUY_DCA",
                    ticker=dca_sym,
                    shares=dca_shares,
                    est_price_usd=dca_px,
                    est_notional_usd=dca_deployable_usd,
                    reason=f"每月發薪日核心被動 DCA 買入 {dca_sym}（US${dca_deployable_usd:,.2f}，長期持有不賣出）",
                    quant_score=None,
                    strategy_tag=TAG_CORE_DCA,
                )
            )
        else:
            notes.append(f"核心被動 DCA 標的 {dca_sym} 暫無最新報價，待下次執行補買（保留 US${dca_deployable_usd:,.2f}）。")

    # 5. Decide whether to scan for new BUY entries today
    # - Before payday_day of a new month (e.g., 1st–4th): only do watchlist review & maturity exits
    # - On T0 (new period start): always scan
    # - After T0 within same period: scan ONLY if `not period_scan_stopped` AND `len(kept_positions) < min_holdings_to_stop`
    sweep_sym_clean = (
        str(cash_sweep_ticker).strip().upper()
        if cash_sweep_ticker and str(cash_sweep_ticker).strip().upper() not in ("NONE", "OFF", "")
        else None
    )
    held_sweep_sym = (state.sweep_ticker or sweep_sym_clean or "SGOV").upper()
    sweep_px_cur = float(latest_prices_usd.get(held_sweep_sym, state.sweep_avg_price or 0.0))
    sweep_mv_usd = float(state.sweep_shares) * sweep_px_cur if (state.sweep_shares > 1e-8 and sweep_px_cur > 0.0) else 0.0

    held_mv_usd = sum(pos.shares * float(latest_prices_usd.get(sym, pos.avg_price)) for sym, pos in kept_positions.items())
    total_equity_usd = round(held_mv_usd + projected_cash_usd + sweep_mv_usd, 2)

    should_scan_buys = False
    if is_new_period_start:
        should_scan_buys = True
    elif run_date.day >= payday_day and not state.period_scan_stopped and len(kept_positions) < min_holdings_to_stop:
        should_scan_buys = True
        notes.append(
            f"啟動期內補倉安全閥：目前僅持有 {len(kept_positions)} 檔（< {min_holdings_to_stop} 檔），今日續掃觀察池。"
        )
    elif state.period_scan_stopped and run_date.day >= payday_day:
        notes.append(f"本期已達停止掃描條件（持有 >= {min_holdings_to_stop} 檔），今日不新增買單。")
    elif run_date.day < payday_day:
        notes.append(f"今日為 {run_date.day} 日（尚未到本月發薪日 T0 = {payday_day} 日），僅執行觀察池健檢與到期持股檢查。")

    if should_scan_buys and regime_state.risk_multiplier <= 0.0:
        notes.append(f"大盤體制為 {regime_state.regime}（風險預算 0%），今日不建立新部位。")
        should_scan_buys = False

    buy_count = 0
    total_buy_new_usd = 0.0
    planned_buy_new_orders: List[PlannedOrder] = []
    if should_scan_buys and total_equity_usd > 0.0:
        regime_max_invested_usd = total_equity_usd * float(regime_state.risk_multiplier)
        deployable_usd = min(projected_cash_usd + sweep_mv_usd, max(0.0, regime_max_invested_usd - held_mv_usd))
        single_cap_usd = total_equity_usd * float(max_single_weight)

        candidates: List[QuantCheckResult] = []
        for sym in resolved_watchlist:
            if sym in kept_positions:
                continue
            passed, q = _passes_entry_gate(sym)
            if passed and q is not None:
                candidates.append(q)
        candidates.sort(key=lambda x: float(x.quant_score), reverse=True)

        for q in candidates:
            if deployable_usd < 20.0:
                break
            sym = q.ticker.upper()
            px = float(latest_prices_usd.get(sym, 0.0))
            if px <= 0.0:
                continue
            ewma_vol = float(getattr(q, "ewma_volatility", 0.0) or 0.0)
            vol_weight = min(float(max_single_weight), float(target_vol) / ewma_vol) if ewma_vol > 1e-6 else float(max_single_weight)
            target_usd = min(single_cap_usd, total_equity_usd * vol_weight, deployable_usd)
            if target_usd < 20.0:
                continue
            est_shares = round(target_usd / px, 4)
            planned_buy_new_orders.append(
                PlannedOrder(
                    action="BUY_NEW",
                    ticker=sym,
                    shares=est_shares,
                    est_price_usd=px,
                    est_notional_usd=round(target_usd, 2),
                    reason=(
                        f"通過 7 大關且量化分 {q.quant_score:.1f} >= {min_quant_score:.0f} "
                        f"（單檔上限 {max_single_weight:.0%}，權重 {target_usd / total_equity_usd:.1%}）"
                    ),
                    quant_score=float(q.quant_score),
                )
            )
            deployable_usd -= target_usd
            total_buy_new_usd += target_usd
            buy_count += 1

    # 5.5 Liquidate just enough SGOV sweep shares if active BUY_NEW orders exceed settled cash
    sell_sweep_notional_usd = 0.0
    if total_buy_new_usd > projected_cash_usd + 1e-6 and sweep_mv_usd > 0.0 and sweep_px_cur > 0.0:
        shortfall_usd = min(sweep_mv_usd, (total_buy_new_usd - projected_cash_usd) + 5.0)
        sell_sh = min(float(state.sweep_shares), round(shortfall_usd / sweep_px_cur, 4))
        if sell_sh > 1e-6:
            sell_sweep_notional_usd = round(sell_sh * sweep_px_cur, 2)
            orders.append(
                PlannedOrder(
                    action="SELL_SWEEP",
                    ticker=held_sweep_sym,
                    shares=sell_sh,
                    est_price_usd=sweep_px_cur,
                    est_notional_usd=sell_sweep_notional_usd,
                    reason=f"調度短債停泊資金（賣出 {held_sweep_sym} 約 US${sell_sweep_notional_usd:,.2f} 供主動策略買股）",
                    quant_score=None,
                    strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                )
            )

    orders.extend(planned_buy_new_orders)

    final_holding_count = len(kept_positions) + buy_count
    scan_stopped_after = bool(
        (run_date.day >= payday_day and final_holding_count >= min_holdings_to_stop)
        or (not is_new_period_start and state.period_scan_stopped)
    )

    # 5.6 Park remaining active idle cash in SGOV once >= 2 active holdings are established (or BEAR regime)
    remaining_active_cash_usd = round(
        max(0.0, projected_cash_usd + sell_sweep_notional_usd - total_buy_new_usd), 2
    )
    can_park_idle = (final_holding_count >= min_holdings_to_stop) or (regime_state.risk_multiplier <= 0.0)
    if (
        sweep_sym_clean
        and run_date.day >= payday_day
        and can_park_idle
        and remaining_active_cash_usd >= 20.0
        and sell_sweep_notional_usd <= 0.0
    ):
        sw_px = float(latest_prices_usd.get(sweep_sym_clean, 0.0))
        if sw_px > 0.0:
            sw_sh = round(remaining_active_cash_usd / sw_px, 4)
            orders.append(
                PlannedOrder(
                    action="BUY_SWEEP",
                    ticker=sweep_sym_clean,
                    shares=sw_sh,
                    est_price_usd=sw_px,
                    est_notional_usd=remaining_active_cash_usd,
                    reason=(
                        f"主動部位已達 {final_holding_count} 檔（或空頭防禦），將剩餘閒置資金 US${remaining_active_cash_usd:,.2f} "
                        f"可調度停泊於 {sweep_sym_clean} 領短債月息"
                    ),
                    quant_score=None,
                    strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
                )
            )

    return RebalancePlan(
        run_date=run_iso,
        period_month=active_period_month,
        regime=regime_state.regime,
        risk_multiplier=float(regime_state.risk_multiplier),
        fx_rate_usd_to_twd=float(fx_rate_usd_to_twd),
        watchlist_review_action=wl_action,
        active_watchlist=resolved_watchlist,
        fresh_deposit_twd=fresh_deposit_twd,
        fresh_deposit_usd=fresh_deposit_usd,
        compounded_cash_before_usd=round(float(state.settled_cash_usd), 2),
        total_equity_usd=total_equity_usd,
        orders=orders,
        scan_stopped_after=scan_stopped_after,
        dca_fresh_deposit_twd=dca_fresh_deposit_twd,
        dca_fresh_deposit_usd=dca_fresh_deposit_usd,
        notes=notes,
    )


def _record_plan_execution_to_ledger_and_state(
    plan: RebalancePlan,
    state: PaperRebalanceState,
    executed_fills: Dict[Tuple[str, str], Tuple[float, float, float]],
    ledger_path: Path = PAPER_LEDGER_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
) -> PaperRebalanceState:
    """Persist DEPOSIT / SELL / BUY fills into `data/paper_ledger.json` and update `paper_rebalance_state.json`.

    `executed_fills` maps `(action, ticker)` -> `(filled_shares, avg_fill_price_usd, fee_usd)`.
    """
    fx = float(plan.fx_rate_usd_to_twd)
    new_positions = dict(state.positions)
    cash_usd = float(state.settled_cash_usd)
    dca_pending_usd = float(state.dca_pending_cash_usd)
    last_dca_month = state.last_dca_executed_month
    sweep_ticker = state.sweep_ticker
    sweep_shares = float(state.sweep_shares)
    sweep_avg_price = float(state.sweep_avg_price)

    # 1. Record SELL exits & SELL_SWEEP first so cash is credited before buys
    for order in plan.orders:
        if order.action == "SELL_SWEEP":
            if ("SELL_SWEEP", order.ticker) not in executed_fills:
                continue
            fill_sh, fill_px, fill_fee = executed_fills[("SELL_SWEEP", order.ticker)]
            if fill_sh <= 1e-8:
                continue
            sw_sell_ev = HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=plan.run_date,
                event_type="SELL",
                ticker=order.ticker,
                market="US",
                shares=round(fill_sh, 6),
                price=round(fill_px, 4),
                cash_amount=0.0,
                fee=round(fill_fee, 4),
                tax=0.0,
                currency="USD",
                fx_rate_to_twd=fx,
                note=f"IBKR Paper 調度短債停泊｜{order.reason}",
                strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
            )
            add_ledger_event(
                sw_sell_ev,
                ledger_path=ledger_path,
                allow_margin=True,
                auto_fill_price=False,
                auto_fill_fx=False,
                auto_fill_fees=False,
                auto_deposit_for_buy=False,
            )
            cash_usd += max(0.0, fill_sh * fill_px - fill_fee)
            sweep_shares = max(0.0, sweep_shares - fill_sh)
            if sweep_shares <= 1e-6:
                sweep_shares = 0.0
                sweep_avg_price = 0.0
        elif order.action == "SELL_EXIT":
            fill_sh, fill_px, fill_fee = executed_fills.get(
                ("SELL_EXIT", order.ticker),
                (order.shares, order.est_price_usd, 0.0),
            )
            if fill_sh <= 1e-8:
                continue
            ev = HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=plan.run_date,
                event_type="SELL",
                ticker=order.ticker,
                market="US",
                shares=round(fill_sh, 6),
                price=round(fill_px, 4),
                cash_amount=0.0,
                fee=round(fill_fee, 4),
                tax=0.0,
                currency="USD",
                fx_rate_to_twd=fx,
                note=f"IBKR Paper 自動出場｜{order.reason}",
                strategy_tag="主動下鞅策略",
            )
            add_ledger_event(
                ev,
                ledger_path=ledger_path,
                allow_margin=True,
                auto_fill_price=False,
                auto_fill_fx=False,
                auto_fill_fees=False,
                auto_deposit_for_buy=False,
            )
            cash_usd += max(0.0, fill_sh * fill_px - fill_fee)
            new_positions.pop(order.ticker, None)
        elif order.action == "HOLD_ROLLOVER":
            if order.ticker in new_positions:
                old_p = new_positions[order.ticker]
                new_positions[order.ticker] = PaperPositionState(
                    ticker=order.ticker,
                    entry_date=plan.run_date,
                    shares=old_p.shares,
                    avg_price=old_p.avg_price,
                    period_month=plan.period_month,
                )

    # 2. Record monthly payday DEPOSITs (Core Passive DCA & Active Submartingale separately tagged)
    if plan.dca_fresh_deposit_usd > 0.0:
        dca_dep_ev = HistoricalLedgerEvent(
            event_id=generate_event_id(),
            date=plan.run_date,
            event_type="DEPOSIT",
            ticker=None,
            market=None,
            shares=0.0,
            price=0.0,
            cash_amount=round(plan.dca_fresh_deposit_usd, 2),
            fee=0.0,
            tax=0.0,
            currency="USD",
            fx_rate_to_twd=fx,
            note=f"IBKR Paper 每月發薪日核心被動 DCA 入金（NT${plan.dca_fresh_deposit_twd:,.0f} @ {fx:.4f}）",
            strategy_tag=TAG_CORE_DCA,
        )
        add_ledger_event(
            dca_dep_ev,
            ledger_path=ledger_path,
            allow_margin=True,
            auto_fill_price=False,
            auto_fill_fx=False,
            auto_fill_fees=False,
            auto_deposit_for_buy=False,
        )
        dca_pending_usd += plan.dca_fresh_deposit_usd

    if plan.fresh_deposit_usd > 0.0:
        dep_ev = HistoricalLedgerEvent(
            event_id=generate_event_id(),
            date=plan.run_date,
            event_type="DEPOSIT",
            ticker=None,
            market=None,
            shares=0.0,
            price=0.0,
            cash_amount=round(plan.fresh_deposit_usd, 2),
            fee=0.0,
            tax=0.0,
            currency="USD",
            fx_rate_to_twd=fx,
            note=f"IBKR Paper 每月發薪日主動下鞅預算入金（NT${plan.fresh_deposit_twd:,.0f} @ {fx:.4f}）",
            strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
        )
        add_ledger_event(
            dep_ev,
            ledger_path=ledger_path,
            allow_margin=True,
            auto_fill_price=False,
            auto_fill_fx=False,
            auto_fill_fees=False,
            auto_deposit_for_buy=False,
        )
        cash_usd += plan.fresh_deposit_usd

    # 3. Record BUY new entries (both Active BUY_NEW and Core Passive BUY_DCA)
    for order in plan.orders:
        if order.action == "BUY_DCA":
            if ("BUY_DCA", order.ticker) not in executed_fills:
                continue
            fill_sh, fill_px, fill_fee = executed_fills[("BUY_DCA", order.ticker)]
            if fill_sh <= 1e-8:
                continue
            dca_buy_ev = HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=plan.run_date,
                event_type="BUY",
                ticker=order.ticker,
                market="US",
                shares=round(fill_sh, 6),
                price=round(fill_px, 4),
                cash_amount=0.0,
                fee=round(fill_fee, 4),
                tax=0.0,
                currency="USD",
                fx_rate_to_twd=fx,
                note=f"IBKR Paper 核心被動 DCA｜{order.reason}",
                strategy_tag=TAG_CORE_DCA,
            )
            add_ledger_event(
                dca_buy_ev,
                ledger_path=ledger_path,
                allow_margin=True,
                auto_fill_price=False,
                auto_fill_fx=False,
                auto_fill_fees=False,
                auto_deposit_for_buy=False,
            )
            dca_pending_usd = max(0.0, dca_pending_usd - (fill_sh * fill_px + fill_fee))
            last_dca_month = plan.period_month
        elif order.action == "BUY_NEW":
            if ("BUY_NEW", order.ticker) not in executed_fills:
                continue
            fill_sh, fill_px, fill_fee = executed_fills[("BUY_NEW", order.ticker)]
            if fill_sh <= 1e-8:
                continue
            buy_ev = HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=plan.run_date,
                event_type="BUY",
                ticker=order.ticker,
                market="US",
                shares=round(fill_sh, 6),
                price=round(fill_px, 4),
                cash_amount=0.0,
                fee=round(fill_fee, 4),
                tax=0.0,
                currency="USD",
                fx_rate_to_twd=fx,
                note=f"IBKR Paper 自動進場｜{order.reason}",
                strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
            )
            add_ledger_event(
                buy_ev,
                ledger_path=ledger_path,
                allow_margin=True,
                auto_fill_price=False,
                auto_fill_fx=False,
                auto_fill_fees=False,
                auto_deposit_for_buy=False,
            )
            cash_usd = max(0.0, cash_usd - (fill_sh * fill_px + fill_fee))
            new_positions[order.ticker] = PaperPositionState(
                ticker=order.ticker,
                entry_date=plan.run_date,
                shares=round(fill_sh, 6),
                avg_price=round(fill_px, 4),
                period_month=plan.period_month,
            )
        elif order.action == "BUY_SWEEP":
            if ("BUY_SWEEP", order.ticker) not in executed_fills:
                continue
            fill_sh, fill_px, fill_fee = executed_fills[("BUY_SWEEP", order.ticker)]
            if fill_sh <= 1e-8:
                continue
            sw_buy_ev = HistoricalLedgerEvent(
                event_id=generate_event_id(),
                date=plan.run_date,
                event_type="BUY",
                ticker=order.ticker,
                market="US",
                shares=round(fill_sh, 6),
                price=round(fill_px, 4),
                cash_amount=0.0,
                fee=round(fill_fee, 4),
                tax=0.0,
                currency="USD",
                fx_rate_to_twd=fx,
                note=f"IBKR Paper 閒置資金停泊｜{order.reason}",
                strategy_tag=TAG_ACTIVE_SUBMARTINGALE,
            )
            add_ledger_event(
                sw_buy_ev,
                ledger_path=ledger_path,
                allow_margin=True,
                auto_fill_price=False,
                auto_fill_fx=False,
                auto_fill_fees=False,
                auto_deposit_for_buy=False,
            )
            cash_usd = max(0.0, cash_usd - (fill_sh * fill_px + fill_fee))
            prev_cost = sweep_shares * sweep_avg_price
            sweep_shares += fill_sh
            sweep_avg_price = (prev_cost + fill_sh * fill_px) / sweep_shares if sweep_shares > 1e-8 else fill_px
            sweep_ticker = order.ticker

    updated_state = PaperRebalanceState(
        last_watchlist_review_month=plan.run_date[:7],
        current_period_month=plan.period_month,
        period_payday_deposited=(
            state.period_payday_deposited
            or plan.fresh_deposit_usd > 0.0
            or plan.dca_fresh_deposit_usd > 0.0
        ),
        period_scan_stopped=plan.scan_stopped_after,
        settled_cash_usd=round(cash_usd, 4),
        last_dca_executed_month=last_dca_month,
        dca_pending_cash_usd=round(dca_pending_usd, 4),
        sweep_ticker=sweep_ticker,
        sweep_shares=round(sweep_shares, 6),
        sweep_avg_price=round(sweep_avg_price, 4),
        positions=new_positions,
    )
    save_rebalance_state(updated_state, state_path=state_path)
    return updated_state


def execute_orders_on_ibkr_paper(
    plan: RebalancePlan,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = 77,
    timeout_sec: int = 15,
) -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    """Connect to local IB Gateway / TWS Paper instance, verify DU account lock, and place market orders."""
    if int(port) not in ALLOWED_PAPER_PORTS:
        raise RuntimeError(
            f"安全鎖攔截：Port {port} 不是 IBKR Paper 模擬交易專用埠（僅允許 {ALLOWED_PAPER_PORTS}）。"
        )

    try:
        from ib_async import IB, MarketOrder, Stock  # type: ignore[import-not-found]
    except ImportError:
        try:
            from ib_insync import IB, MarketOrder, Stock  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "尚未安裝 IBKR Python API 套件，請先執行 `pip install ib_async` 後再以 `--execute` 模式連線 IB Gateway Paper。"
            ) from exc

    ib = IB()
    ib.connect(host, int(port), clientId=int(client_id), timeout=timeout_sec)
    try:
        accounts = list(ib.managedAccounts() or [])
        if not accounts:
            raise RuntimeError("連線 IB Gateway 成功，但查無任何受管理帳號。")
        account_id = str(accounts[0])
        assert_paper_account_safe(port=int(port), account_id=account_id)
        print(f"[IBKR Paper Verified] Connected to Paper Account: {account_id} on {host}:{port}")

        fills: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
        actionable = [o for o in plan.orders if o.action in ("SELL_EXIT", "SELL_SWEEP", "BUY_NEW", "BUY_DCA", "BUY_SWEEP")]
        # Execute SELLs first, then BUYs
        actionable.sort(key=lambda o: 0 if o.action in ("SELL_EXIT", "SELL_SWEEP") else 1)

        for order in actionable:
            contract = Stock(order.ticker, "SMART", "USD")
            ib.qualifyContracts(contract)
            if order.action in ("SELL_EXIT", "SELL_SWEEP"):
                whole_qty = int(round(order.shares))
                if whole_qty < 1:
                    print(f"  [SKIP_WHOLE_SHARE] {order.action} {order.ticker}: shares={order.shares:.4f} < 1")
                    continue
                ib_order = MarketOrder("SELL", whole_qty, tif="DAY")
            else:
                # IBKR API forbids fractional shares (Error 10243) & cashQty (Error 10244) on US equities;
                # submit integer whole shares and let remaining cash roll forward cleanly.
                whole_qty = int(order.shares)
                if whole_qty < 1:
                    print(
                        f"  [SKIP_WHOLE_SHARE] {order.action} {order.ticker}: "
                        f"est_shares={order.shares:.4f} < 1 (保留現金待累積滿 1 股)"
                    )
                    continue
                ib_order = MarketOrder("BUY", whole_qty, tif="DAY")

            trade = ib.placeOrder(contract, ib_order)
            # Wait up to 15s for Paper fill confirmation
            for _ in range(30):
                ib.sleep(0.5)
                if trade.isDone():
                    break

            filled_sh = float(trade.orderStatus.filled or 0.0)
            avg_px = float(trade.orderStatus.avgFillPrice or order.est_price_usd)
            commission = sum(
                float(f.commissionReport.commission or 0.0)
                for f in (trade.fills or [])
                if getattr(f, "commissionReport", None) is not None
            )
            if filled_sh > 0.0:
                fills[(order.action, order.ticker)] = (filled_sh, avg_px, commission)
                print(
                    f"  [FILLED] {order.action} {order.ticker}: {filled_sh:.4f} sh @ US${avg_px:.4f} (fee US${commission:.2f})"
                )
            else:
                print(
                    f"  [PENDING/UNFILLED] {order.action} {order.ticker}: status={trade.orderStatus.status} (未寫入帳本)"
                )
        return fills
    finally:
        ib.disconnect()


def attach_ai_shadow_notes_to_plan(
    plan: RebalancePlan,
    shadow_notes: Dict[str, str],
) -> RebalancePlan:
    """Attach AI Shadow Mode verdicts onto BUY_NEW / HOLD_ROLLOVER order reasons WITHOUT altering orders."""
    if not shadow_notes:
        return plan
    for order in plan.orders:
        if order.action in ("BUY_NEW", "HOLD_ROLLOVER"):
            tag = shadow_notes.get(order.ticker.upper())
            if tag:
                order.reason = f"{order.reason}｜{tag}"
    return plan


def run_ai_shadow_checks(
    plan: RebalancePlan,
    quant_results: Sequence[QuantCheckResult],
    run_date: date,
) -> Dict[str, str]:
    """Run AI BROKEN/verdict shadow check ONLY on BUY_NEW & HOLD_ROLLOVER targets (<10 Tavily calls/mo).

    Strictly read-only Shadow Mode: never blocks orders and gracefully degrades on API errors.
    """
    targets = sorted(
        {o.ticker.upper() for o in plan.orders if o.action in ("BUY_NEW", "HOLD_ROLLOVER")}
    )
    if not targets:
        return {}

    import asyncio
    from engines.ai_evaluator import evaluate_and_build_report, is_fallback_evaluation
    from services.fundamental_fetcher import fetch_point_in_time_fundamentals

    q_by_sym = {q.ticker.upper(): q for q in quant_results}
    shadow_notes: Dict[str, str] = {}

    async def _eval_all() -> None:
        for sym in targets:
            q = q_by_sym.get(sym)
            if q is None:
                continue
            try:
                bundle = fetch_us_stock(ticker=sym, lookback_days=365, fetch_news=True, use_cache=False)
                try:
                    pit_fund = fetch_point_in_time_fundamentals(
                        ticker=sym,
                        market="US",
                        eval_date=run_date.isoformat(),
                        prices_df=bundle.prices,
                    )
                    bundle = bundle.model_copy(update={"fundamentals": pit_fund})
                except Exception:
                    pass
                report = await evaluate_and_build_report(bundle=bundle, quant=q)
                ev = report.ai_eval
                if is_fallback_evaluation(ev):
                    shadow_notes[sym] = "[AI影子: 服務暫無回應]"
                else:
                    sc = float(ev.ai_drift_score) if ev.ai_drift_score is not None else float(ev.drift_continuation_score) * 10.0
                    flag = " ⚠️紅燈警示(僅記錄不擋單)" if ev.submartingale_verdict == "BROKEN" else ""
                    short_sum = (ev.reasoning_summary or "").replace("\n", " ").strip()[:60]
                    shadow_notes[sym] = f"[AI影子: {ev.submartingale_verdict} ({sc:.0f}分){flag}｜{short_sum}]"
            except Exception as exc:
                shadow_notes[sym] = f"[AI影子: 略過({type(exc).__name__})]"

    try:
        asyncio.run(_eval_all())
    except Exception:
        pass
    return shadow_notes


def fetch_live_market_inputs(
    tickers: Sequence[str],
    run_date: date,
) -> Tuple[List[QuantCheckResult], Dict[str, float], MarketRegimeState, float]:
    """Fetch live US stock bundles, evaluate v2.0 Quant + Regime, and get latest USDTWD=X rate."""
    bm_ticker = DEFAULT_BENCHMARK_BY_MARKET["US"]
    bm_bundle = fetch_us_stock(ticker=bm_ticker, lookback_days=400, fetch_news=False, use_cache=False)
    regime_state = classify_market_regime(
        benchmark_prices=bm_bundle.prices,
        market="US",
        benchmark_ticker=bm_bundle.ticker,
    )

    bundles = []
    latest_prices: Dict[str, float] = {}
    if bm_bundle.prices:
        latest_prices[bm_bundle.ticker.upper()] = float(bm_bundle.prices[-1].close)
    for sym in tickers:
        b = fetch_us_stock(ticker=sym, lookback_days=365, fetch_news=False, use_cache=False)
        bundles.append(b)
        if b.prices:
            latest_prices[b.ticker.upper()] = float(b.prices[-1].close)

    cfg = QuantConfig(asset_mode="STOCK", enforce_liquidity_guard=True, enforce_fdr=False)
    quant_results = evaluate_batch(bundles=bundles, config=cfg, market_regime=regime_state.regime)
    fx_rate = get_fx_rate_to_twd(currency="USD", target_date=run_date.isoformat(), use_cache=True)
    return quant_results, latest_prices, regime_state, float(fx_rate)


def _print_plan_summary(plan: RebalancePlan, mode_label: str) -> None:
    print("=" * 78)
    print(f"IBKR Paper 自動再平衡計畫 | 模式：{mode_label} | 執行日：{plan.run_date}")
    print(
        f"大盤體制：{plan.regime}（風險預算 {plan.risk_multiplier:.0%}） | "
        f"匯率：1 USD = {plan.fx_rate_usd_to_twd:.4f} TWD"
    )
    print(f"觀察池健檢：{plan.watchlist_review_action} | 清單：{', '.join(plan.active_watchlist)}")
    print(
        f"前期結餘現金：US${plan.compounded_cash_before_usd:,.2f} | "
        f"本期新入金：NT${plan.fresh_deposit_twd:,.0f} (US${plan.fresh_deposit_usd:,.2f}) | "
        f"推估總淨值：US${plan.total_equity_usd:,.2f}"
    )
    for note in plan.notes:
        print(f"  - {note}")
    print("-" * 78)
    if not plan.orders:
        print("  (今日無任何買賣或續抱異動指令)")
    else:
        for o in plan.orders:
            print(
                f"  [{o.action:<13}] {o.ticker:<6} | {o.shares:>9.4f} sh @ US${o.est_price_usd:>8.2f} "
                f"(~US${o.est_notional_usd:>8.2f}) | {o.reason}"
            )
    print("=" * 78)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="IBKR Paper Trading Automated Submartingale Rebalancer")
    parser.add_argument("--execute", action="store_true", help="真正連線 IB Gateway Paper 下單並寫入 data/paper_ledger.json（預設為 Dry-Run 預覽）")
    parser.add_argument("--simulate-fills", action="store_true", help="離線模擬成交（不連線 IB Gateway，以收盤價直接寫入 data/paper_ledger.json 供測試）")
    parser.add_argument("--host", default="127.0.0.1", help="IB Gateway / TWS 主機位址（預設 127.0.0.1）")
    parser.add_argument("--port", type=int, default=4002, help="IBKR Paper 專用 Port（IB Gateway=4002, TWS=7497）")
    parser.add_argument("--client-id", type=int, default=77, help="IBKR API Client ID（預設 77）")
    parser.add_argument("--monthly-twd", type=float, default=330000.0, help="每月發薪日預設新投入總預算（台幣，預設 330000 ≈ US$10,000，對齊 IBKR 整數股門檻）")
    parser.add_argument("--dca-split-ratio", type=float, default=0.5, help="每月總預算撥給『核心被動 DCA』之比例（預設 0.5 = 各半 NT$165,000 ≈ US$5,000；設 0 則全數投入主動策略）")
    parser.add_argument("--dca-ticker", default="SPY", help="核心被動 DCA 買入標的（預設 SPY）")
    parser.add_argument("--cash-sweep-ticker", default="SGOV", help="主動策略閒置現金可調度停泊 ETF（預設 SGOV；設 NONE 則不停泊）")
    parser.add_argument("--payday", type=int, default=5, help="每月發薪日 T0（預設 5 號）")
    parser.add_argument("--holding-days", type=int, default=21, help="單筆持有交易日數 H（預設 21 天）")
    parser.add_argument("--min-score", type=float, default=60.0, help="量化分數門檻（預設 60.0）")
    parser.add_argument("--max-weight", type=float, default=0.25, help="單檔權重上限（預設 0.25 = 25%%）")
    parser.add_argument("--no-compound", action="store_true", help="停用獲利複利滾入下期（預設啟用複利）")
    parser.add_argument("--ai-shadow", action="store_true", help="選配：啟用 AI 影子模式新聞記錄（預設關閉，0 Tavily / 0 Gemini 消耗）")
    parser.add_argument("--use-composite-gate", action="store_true", help="相容旗標（綜合分數門檻已預設開啟）")
    parser.add_argument("--no-composite-gate", action="store_true", help="停用 0 額度綜合分數門檻（預設啟用 >= 65.0）")
    parser.add_argument("--composite-threshold", type=float, default=65.0, help="0 額度綜合分數門檻值（預設 65.0）")
    parser.add_argument("--as-of", default=None, help="指定執行日期 YYYY-MM-DD（預設今天）")
    args = parser.parse_args(argv)

    run_dt = date.fromisoformat(args.as_of) if args.as_of else date.today()
    state = load_rebalance_state(DEFAULT_STATE_PATH)
    current_wl = load_watchlist_tickers(DEFAULT_WATCHLIST_PATH, us_only=True)

    # Use dynamic US Top-50 universe directly (maintained by services/top_universe_sync.py);
    # do NOT rotate back to legacy 8-stock discovery pools or overwrite daily_watchlist.txt.
    wl_action_preview = "KEEP_DYNAMIC_US_TOP50"
    resolved_wl = current_wl
    all_needed_tickers = list(dict.fromkeys(list(resolved_wl) + list(state.positions.keys())))
    if not all_needed_tickers:
        print("觀察清單與現有持倉皆為空，無法執行掃描。")
        return 1

    quant_results, latest_prices, regime_state, fx_rate = fetch_live_market_inputs(all_needed_tickers, run_dt)
    dca_sym_clean = str(args.dca_ticker or "SPY").strip().upper()
    if float(args.dca_split_ratio) > 0.0 and dca_sym_clean not in latest_prices:
        dca_b = fetch_us_stock(ticker=dca_sym_clean, lookback_days=120, fetch_news=False, use_cache=False)
        if dca_b.prices:
            latest_prices[dca_sym_clean] = float(dca_b.prices[-1].close)
    sweep_sym_arg = str(args.cash_sweep_ticker or "").strip().upper()
    sweep_sym_clean = None if sweep_sym_arg in ("", "NONE", "OFF") else sweep_sym_arg
    for _sw_need in {sweep_sym_clean, state.sweep_ticker}:
        if _sw_need and _sw_need not in latest_prices:
            sw_b = fetch_us_stock(ticker=_sw_need, lookback_days=120, fetch_news=False, use_cache=False)
            if sw_b.prices:
                latest_prices[_sw_need] = float(sw_b.prices[-1].close)

    if not args.no_composite_gate:
        from services.fundamental_fetcher import (
            compute_deterministic_composite_score,
            fetch_point_in_time_fundamentals,
        )

        gated_q: List[QuantCheckResult] = []
        for qr in quant_results:
            if qr.is_statistically_submartingale and qr.quant_score >= float(args.min_score):
                try:
                    b_live = fetch_us_stock(ticker=qr.ticker, lookback_days=365, fetch_news=False, use_cache=True)
                    pit_f = fetch_point_in_time_fundamentals(
                        ticker=qr.ticker,
                        market="US",
                        eval_date=run_dt.isoformat(),
                        prices_df=b_live.prices,
                    )
                except Exception:
                    pit_f = None
                c_res = compute_deterministic_composite_score(
                    quant_score=qr.quant_score,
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

    plan = build_paper_rebalance_plan(
        run_date=run_dt,
        state=state,
        active_watchlist=resolved_wl,
        quant_results=quant_results,
        latest_prices_usd=latest_prices,
        regime_state=regime_state,
        fx_rate_usd_to_twd=fx_rate,
        monthly_budget_twd=float(args.monthly_twd),
        payday_day=int(args.payday),
        holding_days=int(args.holding_days),
        min_quant_score=float(args.min_score),
        max_single_weight=float(args.max_weight),
        compound_profits=(not args.no_compound),
        dca_split_ratio=float(args.dca_split_ratio),
        dca_ticker=dca_sym_clean,
        cash_sweep_ticker=sweep_sym_clean,
        watchlist_review_action_override=wl_action_preview,
    )

    # Optional AI Shadow Mode (OFF by default — 0 Tavily / 0 Gemini calls unless --ai-shadow is passed)
    if (args.execute or args.simulate_fills) and args.ai_shadow:
        shadow_notes = run_ai_shadow_checks(plan=plan, quant_results=quant_results, run_date=run_dt)
        if shadow_notes:
            attach_ai_shadow_notes_to_plan(plan, shadow_notes)
            plan.notes.append(f"AI 影子模式已審查 {len(shadow_notes)} 檔進場／續抱標的（僅記錄判定於日誌與帳本，暫不擋單）。")

    mode_label = "EXECUTE (IBKR Paper)" if args.execute else ("SIMULATE-FILLS (Local)" if args.simulate_fills else "DRY-RUN (僅預覽)")
    _print_plan_summary(plan, mode_label=mode_label)

    if not args.execute and not args.simulate_fills:
        print("\n💡 目前為 Dry-Run 預覽模式（未送出任何委託、未修改帳本）。確認無誤後請加上 `--execute` 執行 IBKR Paper 下單。")
        return 0

    if plan.watchlist_review_action in ("ROTATED_TO_BEST_GREEN", "ROTATED_TO_BEST_YELLOW_A"):
        save_watchlist_tickers(plan.active_watchlist, DEFAULT_WATCHLIST_PATH)
        print(f"已更新觀察清單檔案：{DEFAULT_WATCHLIST_PATH}")

    if args.execute:
        fills = execute_orders_on_ibkr_paper(
            plan=plan,
            host=args.host,
            port=args.port,
            client_id=args.client_id,
        )
    else:
        fills = {
            (o.action, o.ticker): (o.shares, o.est_price_usd, 0.0)
            for o in plan.orders
            if o.action in ("SELL_EXIT", "SELL_SWEEP", "BUY_NEW", "BUY_DCA", "BUY_SWEEP")
        }

    updated = _record_plan_execution_to_ledger_and_state(
        plan=plan,
        state=state,
        executed_fills=fills,
        ledger_path=PAPER_LEDGER_PATH,
        state_path=DEFAULT_STATE_PATH,
    )
    ledger_events = load_ledger(PAPER_LEDGER_PATH)
    print(
        f"\n✅ 執行完成！已同步寫入模擬帳本 `{PAPER_LEDGER_PATH.name}`（共 {len(ledger_events)} 筆紀錄），"
        f"剩餘現金 US${updated.settled_cash_usd:,.2f}，目前持倉 {len(updated.positions)} 檔。"
    )
    from services.watchlist_sync import LAST_SYNC_STATUS

    sync_info = LAST_SYNC_STATUS.get("data/paper_ledger.json")
    if sync_info and sync_info.get("ok"):
        print(f"☁️ 已自動同步至 GitHub → streamlit.app（{sync_info.get('synced_at')}）")
    elif sync_info and sync_info.get("error"):
        print(f"⚠️ 本機已存檔，但 GitHub 雲端同步失敗：{sync_info.get('error')}")
    else:
        print("💾 僅儲存於本機（未偵測到 GITHUB_TOKEN，略過雲端自動同步）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
