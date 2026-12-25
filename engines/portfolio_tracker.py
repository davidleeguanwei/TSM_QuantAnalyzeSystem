"""Layer 2: Historical Portfolio Event-Replay, Moving Average Cost, TWR & XIRR Attribution Engine.

Strictly follows 07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC.md:
- Replays real historical transactions chronologically on a daily calendar axis.
- Values holdings strictly at UNADJUSTED daily Close (`Close`, never `Adj Close`) so explicit
  `DIVIDEND` cash events in the ledger are NEVER double-counted.
- Uses Moving Average Cost (移動平均成本法) for realized and unrealized PnL.
- Computes unitized NAV TWR (基金淨值法), exact XIRR via `scipy.optimize.brentq`,
  underwater drawdown & MDD period, annualized volatility/Sharpe, calendar-year breakdown,
  benchmark overlay, and TWR-vs-XIRR Timing Alpha attribution diagnosis.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from models.schemas import (
    AnnualPerformanceRow,
    AssetPositionSummary,
    CurrencyType,
    HistoricalLedgerEvent,
    HistoricalNavPoint,
    HistoricalPortfolioReport,
    MarketType,
    SplitMismatchAlert,
)
from services.fx_fetcher import (
    DEFAULT_USDTWD_FALLBACK,
    fetch_unadjusted_close_and_splits_history,
    fetch_unadjusted_close_history,
    fetch_usdtwd_history,
    lookup_rate_on_or_before,
)
from services.portfolio_store import LedgerValidationError, validate_ledger_events

logger = logging.getLogger(__name__)


@dataclass
class _PositionState:
    ticker: str
    name: str
    market: MarketType
    currency: CurrencyType
    shares: float = 0.0
    cost_basis_local: float = 0.0
    cost_basis_twd: float = 0.0
    realized_pnl_twd: float = 0.0
    total_dividends_twd: float = 0.0
    last_known_price_local: float = 0.0


def compute_xirr(cash_flows: Sequence[Tuple[str, float]]) -> Optional[float]:
    """Compute exact Money-Weighted Annualized Return (XIRR) using `scipy.optimize.brentq`.

    Parameters
    ----------
    cash_flows:
        Sequence of `(iso_date, amount)` pairs where investor outflows (DEPOSIT) are negative
        and investor inflows (WITHDRAW, terminal portfolio value) are positive.
    """
    valid_flows = [(date.fromisoformat(d), float(cf)) for d, cf in cash_flows if abs(float(cf)) > 1e-12]
    if len(valid_flows) < 2:
        return None

    has_pos = any(cf > 0.0 for _, cf in valid_flows)
    has_neg = any(cf < 0.0 for _, cf in valid_flows)
    if not (has_pos and has_neg):
        return None

    valid_flows.sort(key=lambda x: x[0])
    d0 = valid_flows[0][0]
    total_span_days = (valid_flows[-1][0] - d0).days
    if total_span_days < 1:
        return None

    day_fracs = [(d - d0).days / 365.0 for d, _ in valid_flows]
    amounts = [cf for _, cf in valid_flows]

    def _npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 0.0:
            return float("inf")
        total = 0.0
        for cf, t in zip(amounts, day_fracs):
            try:
                total += cf / (base ** t)
            except OverflowError:
                return float("inf") if cf > 0 else float("-inf")
        return total

    # Scan candidate grid for a valid sign-change bracket
    grid = [
        -0.9999,
        -0.99,
        -0.95,
        -0.8,
        -0.5,
        -0.25,
        -0.1,
        0.0,
        0.05,
        0.15,
        0.3,
        0.6,
        1.0,
        2.0,
        5.0,
        10.0,
        25.0,
        50.0,
        100.0,
    ]
    prev_r = grid[0]
    prev_v = _npv(prev_r)
    for curr_r in grid[1:]:
        curr_v = _npv(curr_r)
        if not (math.isfinite(prev_v) and math.isfinite(curr_v)):
            prev_r, prev_v = curr_r, curr_v
            continue
        if abs(curr_v) < 1e-10:
            return float(curr_r)
        if prev_v * curr_v <= 0.0:
            try:
                raw_root = brentq(_npv, prev_r, curr_r, xtol=1e-12, rtol=1e-12, maxiter=200)
                root = float(raw_root[0] if isinstance(raw_root, tuple) else raw_root)
                if math.isfinite(root):
                    return root
            except Exception:
                pass
        prev_r, prev_v = curr_r, curr_v

    return None


def _build_attribution_diagnosis(
    total_days: int,
    twr_annualized: float,
    xirr_annualized: Optional[float],
) -> str:
    """Generate objective TWR vs. XIRR behavioral attribution diagnosis (Section 6)."""
    if total_days < 30:
        return "提示：歷史紀錄期間未滿 30 天，年化數據僅供參考。"
    if xirr_annualized is None or not math.isfinite(xirr_annualized):
        return (
            "提示：歷史現金流結構無法收斂出唯一 XIRR，"
            "建議以歷史 TWR（時間加權報酬）作為主要績效評估基準。"
        )

    timing_alpha = xirr_annualized - twr_annualized
    if timing_alpha > 0.015:
        return (
            f"✅ 歷史加減碼時機優異：口袋真實年化報酬 (XIRR {xirr_annualized:+.2%}) "
            f"顯著高於組合本身淨值成長 (TWR {twr_annualized:+.2%})（Timing Alpha {timing_alpha:+.2%}），"
            "顯示過去在相對低檔區間投入了較高比例的資金。"
        )
    if timing_alpha < -0.015:
        return (
            f"⚠️ 歷史資金集中於高點：投資標的本身表現良好 (TWR {twr_annualized:+.2%})，"
            f"但大額資金多在相對高位進場 (XIRR {xirr_annualized:+.2%}，Timing Alpha {timing_alpha:+.2%})，"
            "拉低了整體資金加權報酬。"
        )
    return (
        f"⚖️ 紀律型定期定額軌跡：歷史資金投入節奏平穩 (TWR {twr_annualized:+.2%} vs. "
        f"XIRR {xirr_annualized:+.2%}，Timing Alpha {timing_alpha:+.2%})，"
        "個人口袋真實報酬與資產組合本身表現高度貼合。"
    )


def _infer_market_from_ticker(ticker: str) -> MarketType:
    cleaned = ticker.strip().upper()
    if cleaned.endswith(".TW") or cleaned.endswith(".TWO") or cleaned.isdigit():
        return "TW"
    return "US"


def detect_split_mismatches(
    events: Sequence[HistoricalLedgerEvent],
    price_histories: Dict[str, Dict[str, float]],
    split_histories: Dict[str, Dict[str, float]],
    asset_names: Dict[str, str],
) -> List[SplitMismatchAlert]:
    """Detect BUY/SELL ledger events whose recorded price/shares are on a pre-split scale
    while yfinance historical Close prices have already been adjusted for a subsequent split/reverse-split.
    """
    alerts: List[SplitMismatchAlert] = []
    for ev in events:
        if ev.event_type not in ("BUY", "SELL") or not ev.ticker or ev.price <= 0.0 or ev.shares <= 0.0:
            continue
        t_key = ev.ticker.strip().upper()
        splits_map = split_histories.get(t_key, {})
        if not splits_map:
            continue

        # Find all splits strictly after the trade date
        subsequent = [(sd, ratio) for sd, ratio in sorted(splits_map.items()) if sd > ev.date and ratio > 0.0]
        if not subsequent:
            continue

        cum_ratio = 1.0
        for _, ratio in subsequent:
            cum_ratio *= ratio
        if abs(cum_ratio - 1.0) <= 1e-4:
            continue

        yf_close = lookup_rate_on_or_before(price_histories.get(t_key, {}), ev.date, fallback=None)
        if yf_close is None or yf_close <= 0.0:
            continue

        ratio_raw = ev.price / yf_close
        err_unadjusted = abs(math.log(ratio_raw))
        err_after_split = abs(math.log(ratio_raw / cum_ratio))

        # Trigger only when recorded price significantly deviates from yfinance Close (> ~40%)
        # AND applying the cumulative split ratio brings it much closer to yfinance Close.
        if err_unadjusted > 0.35 and err_after_split < err_unadjusted * 0.5:
            suggested_shares = round(ev.shares * cum_ratio, 6)
            suggested_price = round(ev.price / cum_ratio, 6)
            split_dates = [sd for sd, _ in subsequent]
            kind_str = "拆股" if cum_ratio > 1.0 else "併股 (Reverse Split)"
            alerts.append(
                SplitMismatchAlert(
                    event_id=ev.event_id,
                    date=ev.date,
                    ticker=t_key,
                    name=ev.name or asset_names.get(t_key, t_key),
                    event_type=ev.event_type,
                    recorded_shares=round(ev.shares, 6),
                    recorded_price=round(ev.price, 6),
                    yf_close_on_date=round(yf_close, 4),
                    detected_split_ratio=round(cum_ratio, 6),
                    suggested_shares=suggested_shares,
                    suggested_price=suggested_price,
                    split_dates=split_dates,
                    explanation=(
                        f"{t_key} 於 {', '.join(split_dates)} 發生 {kind_str}（累積比例 {cum_ratio:g}x），"
                        f"帳本紀錄單價 {ev.price:,.4f} 與還原收盤價 {yf_close:,.4f} 口徑不一致；"
                        f"建議對齊為 {suggested_shares:g} 股 × {suggested_price:,.4f}（總成本不變）。"
                    ),
                )
            )
    return alerts


def analyze_historical_portfolio(
    events: Sequence[HistoricalLedgerEvent],
    benchmark_ticker: str = "VOO",
    as_of_date: Optional[str] = None,
    price_histories: Optional[Dict[str, Dict[str, float]]] = None,
    split_histories: Optional[Dict[str, Dict[str, float]]] = None,
    fx_rates: Optional[Dict[str, float]] = None,
    benchmark_prices: Optional[Dict[str, float]] = None,
    asset_names: Optional[Dict[str, str]] = None,
    allow_margin: bool = False,
    risk_free_rate: float = 0.015,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> HistoricalPortfolioReport:
    """Replay real historical ledger events and produce a complete attribution report.

    All market price lookups use strictly UNADJUSTED daily Close (`Close`, not `Adj Close`).
    Passing `price_histories`, `fx_rates`, and `benchmark_prices` directly enables deterministic
    offline unit testing without network calls.
    """
    sorted_events = validate_ledger_events(events, allow_margin=allow_margin)
    if not sorted_events:
        raise LedgerValidationError("歷史帳本為空，無法執行歷史績效結算。")

    first_event_date = sorted_events[0].date
    resolved_as_of = as_of_date or max(date.today().isoformat(), sorted_events[-1].date)
    if resolved_as_of < sorted_events[-1].date:
        resolved_as_of = sorted_events[-1].date

    # Discover all tickers & markets referenced in the ledger
    ticker_markets: Dict[str, MarketType] = {}
    has_usd = False
    for ev in sorted_events:
        if ev.currency == "USD":
            has_usd = True
        if ev.ticker:
            t_key = ev.ticker.strip().upper()
            ticker_markets[t_key] = ev.market or _infer_market_from_ticker(t_key)

    resolved_prices: Dict[str, Dict[str, float]] = {
        k.strip().upper(): dict(v) for k, v in (price_histories or {}).items()
    }
    resolved_splits: Dict[str, Dict[str, float]] = {
        k.strip().upper(): dict(v) for k, v in (split_histories or {}).items()
    }
    resolved_names: Dict[str, str] = {
        k.strip().upper(): v for k, v in (asset_names or {}).items()
    }

    # Fetch missing unadjusted Close & Stock Splits histories
    for t_key, mkt in ticker_markets.items():
        if t_key not in resolved_prices:
            _, fetched_name, close_map, splits_map = fetch_unadjusted_close_and_splits_history(
                ticker=t_key,
                market=mkt,
                start_date=first_event_date,
                end_date=resolved_as_of,
                use_cache=use_cache,
                cache_dir=cache_dir,
            )
            resolved_prices[t_key] = close_map
            if t_key not in resolved_splits:
                resolved_splits[t_key] = splits_map
            if t_key not in resolved_names:
                resolved_names[t_key] = fetched_name

    split_mismatch_alerts = detect_split_mismatches(
        events=sorted_events,
        price_histories=resolved_prices,
        split_histories=resolved_splits,
        asset_names=resolved_names,
    )

    # Fetch missing FX history if USD events exist
    resolved_fx: Dict[str, float] = dict(fx_rates) if fx_rates is not None else {}
    if has_usd and fx_rates is None:
        resolved_fx = fetch_usdtwd_history(
            start_date=first_event_date,
            end_date=resolved_as_of,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    # Fetch missing benchmark Close history
    bm_ticker_std = benchmark_ticker.strip().upper()
    resolved_bm: Dict[str, float] = dict(benchmark_prices) if benchmark_prices is not None else {}
    if benchmark_prices is None and bm_ticker_std:
        bm_market = _infer_market_from_ticker(bm_ticker_std)
        bm_ticker_std, _, resolved_bm = fetch_unadjusted_close_history(
            ticker=bm_ticker_std,
            market=bm_market,
            start_date=first_event_date,
            end_date=resolved_as_of,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    # Build chronological replay date axis
    timeline_set = {ev.date for ev in sorted_events}
    timeline_set.add(resolved_as_of)
    for close_map in resolved_prices.values():
        for d in close_map:
            if first_event_date <= d <= resolved_as_of:
                timeline_set.add(d)
    for d in resolved_bm:
        if first_event_date <= d <= resolved_as_of:
            timeline_set.add(d)
    timeline_dates = sorted(timeline_set)

    # Group events by date (already sorted by same-day accounting priority)
    events_by_date: Dict[str, List[HistoricalLedgerEvent]] = defaultdict(list)
    for ev in sorted_events:
        events_by_date[ev.date].append(ev)

    # Portfolio replay state
    positions: Dict[str, _PositionState] = {}
    cash_twd = 0.0
    cumulative_net_principal_twd = 0.0
    total_fees_and_taxes_twd = 0.0
    unattributed_income_twd = 0.0
    units = 0.0
    last_unit_nav = 1.0
    running_peak_nav = 1.0
    peak_date = timeline_dates[0]
    max_drawdown = 0.0
    mdd_peak_date = timeline_dates[0]
    mdd_trough_date = timeline_dates[0]
    bm_base_price: Optional[float] = None
    last_usd_fx = DEFAULT_USDTWD_FALLBACK

    xirr_cash_flows: List[Tuple[str, float]] = []
    nav_series: List[HistoricalNavPoint] = []

    def _resolve_fx(currency: CurrencyType, target_date: str) -> float:
        if currency == "TWD":
            return 1.0
        rate = lookup_rate_on_or_before(resolved_fx, target_date, fallback=last_usd_fx)
        return float(rate) if (rate is not None and rate > 0.0) else last_usd_fx

    def _mark_holdings_twd(target_date: str) -> float:
        total_mv = 0.0
        for t_key, pos in positions.items():
            if pos.shares <= 1e-12:
                continue
            px_local = lookup_rate_on_or_before(
                resolved_prices.get(t_key, {}),
                target_date,
                fallback=pos.last_known_price_local,
            )
            if px_local is None or px_local <= 0.0:
                px_local = pos.last_known_price_local
            fx = _resolve_fx(pos.currency, target_date)
            total_mv += pos.shares * px_local * fx
        return total_mv

    for curr_date in timeline_dates:
        day_events = events_by_date.get(curr_date, [])
        # Update last_usd_fx from today's FX series if present
        if curr_date in resolved_fx and resolved_fx[curr_date] > 0.0:
            last_usd_fx = resolved_fx[curr_date]

        # 1. Pre-flow total portfolio value (before today's external cash flows & trades)
        pre_flow_value_twd = _mark_holdings_twd(curr_date) + cash_twd

        # 2. Apply external cash flows first to lock NAV & adjust units cleanly
        external_flow_twd = 0.0
        for ev in day_events:
            if ev.currency == "USD" and ev.fx_rate_to_twd > 0.0:
                last_usd_fx = ev.fx_rate_to_twd
            if ev.event_type == "DEPOSIT":
                amt_twd = ev.cash_amount * ev.fx_rate_to_twd
                external_flow_twd += amt_twd
                xirr_cash_flows.append((curr_date, -amt_twd))
            elif ev.event_type == "WITHDRAW":
                amt_twd = ev.cash_amount * ev.fx_rate_to_twd
                external_flow_twd -= amt_twd
                xirr_cash_flows.append((curr_date, amt_twd))

        if abs(external_flow_twd) > 1e-12:
            if units <= 1e-9:
                # Initial funding (or re-funding after full withdrawal)
                nav_for_flow = last_unit_nav if last_unit_nav > 0.0 else 1.0
                units = max(0.0, external_flow_twd / nav_for_flow)
            else:
                nav_before_flow = pre_flow_value_twd / units
                if nav_before_flow <= 1e-12:
                    nav_before_flow = last_unit_nav if last_unit_nav > 0.0 else 1.0
                units = max(0.0, units + (external_flow_twd / nav_before_flow))
            cash_twd += external_flow_twd
            cumulative_net_principal_twd += external_flow_twd

        # 3. Replay internal portfolio events (BUY / SELL / DIVIDEND / INCOME / STOCK_SPLIT)
        for ev in day_events:
            if ev.event_type in ("DEPOSIT", "WITHDRAW"):
                continue

            fx_ev = float(ev.fx_rate_to_twd)
            t_key = ev.ticker.strip().upper() if ev.ticker else ""

            if ev.event_type == "INCOME":
                net_local = ev.cash_amount - ev.fee - ev.tax
                net_twd = net_local * fx_ev
                cash_twd += net_twd
                total_fees_and_taxes_twd += (ev.fee + ev.tax) * fx_ev
                if t_key and t_key in positions:
                    positions[t_key].total_dividends_twd += net_twd
                else:
                    unattributed_income_twd += net_twd
                continue

            if t_key and t_key not in positions:
                mkt = ev.market or _infer_market_from_ticker(t_key)
                positions[t_key] = _PositionState(
                    ticker=t_key,
                    name=resolved_names.get(t_key, t_key),
                    market=mkt,
                    currency=ev.currency,
                )

            pos = positions[t_key]

            if ev.event_type == "BUY":
                buy_cost_local = ev.shares * ev.price + ev.fee + ev.tax
                buy_cost_twd = buy_cost_local * fx_ev
                cash_twd -= buy_cost_twd
                pos.shares += ev.shares
                pos.cost_basis_local += buy_cost_local
                pos.cost_basis_twd += buy_cost_twd
                pos.last_known_price_local = ev.price
                total_fees_and_taxes_twd += (ev.fee + ev.tax) * fx_ev

            elif ev.event_type == "SELL":
                sell_shares = min(ev.shares, pos.shares) if (ev.shares - pos.shares) <= 1e-4 else ev.shares
                avg_cost_local = pos.cost_basis_local / pos.shares if pos.shares > 1e-12 else 0.0
                avg_cost_twd = pos.cost_basis_twd / pos.shares if pos.shares > 1e-12 else 0.0
                cost_sold_local = avg_cost_local * sell_shares
                cost_sold_twd = avg_cost_twd * sell_shares
                proceeds_local = ev.shares * ev.price - ev.fee - ev.tax
                proceeds_twd = proceeds_local * fx_ev

                pos.realized_pnl_twd += proceeds_twd - cost_sold_twd
                remaining_shares = pos.shares - sell_shares
                if remaining_shares <= 1e-4:
                    pos.shares = 0.0
                    pos.cost_basis_local = 0.0
                    pos.cost_basis_twd = 0.0
                else:
                    pos.shares = remaining_shares
                    pos.cost_basis_local = max(0.0, pos.cost_basis_local - cost_sold_local)
                    pos.cost_basis_twd = max(0.0, pos.cost_basis_twd - cost_sold_twd)

                cash_twd += proceeds_twd
                pos.last_known_price_local = ev.price
                total_fees_and_taxes_twd += (ev.fee + ev.tax) * fx_ev

            elif ev.event_type == "DIVIDEND":
                gross_local = ev.cash_amount if ev.cash_amount > 0.0 else ev.shares * ev.price
                net_local = gross_local - ev.fee - ev.tax
                net_twd = net_local * fx_ev
                cash_twd += net_twd
                pos.total_dividends_twd += net_twd
                total_fees_and_taxes_twd += (ev.fee + ev.tax) * fx_ev

            elif ev.event_type == "STOCK_SPLIT":
                pos.shares *= ev.shares
                if pos.last_known_price_local > 0.0 and ev.shares > 0.0:
                    pos.last_known_price_local /= ev.shares

        # 4. End-of-day valuation, unit NAV & underwater drawdown
        post_flow_value_twd = _mark_holdings_twd(curr_date) + cash_twd
        if units > 1e-9:
            unit_nav = max(0.0, post_flow_value_twd / units)
            last_unit_nav = unit_nav
        else:
            unit_nav = last_unit_nav

        if unit_nav > running_peak_nav:
            running_peak_nav = unit_nav
            peak_date = curr_date

        drawdown_pct = (unit_nav / running_peak_nav) - 1.0 if running_peak_nav > 0.0 else 0.0
        drawdown_pct = min(0.0, drawdown_pct)
        if drawdown_pct < max_drawdown:
            max_drawdown = drawdown_pct
            mdd_peak_date = peak_date
            mdd_trough_date = curr_date

        # 5. Benchmark normalized NAV
        bm_px = lookup_rate_on_or_before(resolved_bm, curr_date, fallback=None)
        if bm_px is not None and bm_px > 0.0:
            if bm_base_price is None:
                bm_base_price = bm_px
            bm_nav = bm_px / bm_base_price
        else:
            bm_nav = nav_series[-1].benchmark_nav if nav_series else 1.0

        nav_series.append(
            HistoricalNavPoint(
                date=curr_date,
                pre_flow_value_twd=round(pre_flow_value_twd, 2),
                external_cash_flow_twd=round(external_flow_twd, 2),
                post_flow_value_twd=round(post_flow_value_twd, 2),
                unit_nav=round(unit_nav, 6),
                benchmark_nav=round(bm_nav, 6),
                drawdown_pct=round(drawdown_pct, 6),
                cumulative_net_principal_twd=round(cumulative_net_principal_twd, 2),
                cash_balance_twd=round(cash_twd, 2),
            )
        )

    # Final totals & position summaries
    final_point = nav_series[-1]
    current_total_value_twd = final_point.post_flow_value_twd
    current_cash_twd = final_point.cash_balance_twd

    asset_summaries: List[AssetPositionSummary] = []
    total_realized_pnl_twd = 0.0
    total_unrealized_pnl_twd = 0.0
    total_dividends_twd = unattributed_income_twd

    for t_key, pos in sorted(positions.items()):
        latest_px = lookup_rate_on_or_before(
            resolved_prices.get(t_key, {}),
            resolved_as_of,
            fallback=pos.last_known_price_local,
        )
        if latest_px is None or latest_px <= 0.0:
            latest_px = pos.last_known_price_local
        latest_fx = _resolve_fx(pos.currency, resolved_as_of)

        mv_twd = pos.shares * latest_px * latest_fx if pos.shares > 1e-12 else 0.0
        avg_cost_local = (pos.cost_basis_local / pos.shares) if pos.shares > 1e-12 else 0.0
        unrealized_twd = (mv_twd - pos.cost_basis_twd) if pos.shares > 1e-12 else 0.0
        unrealized_pct = (unrealized_twd / pos.cost_basis_twd) if pos.cost_basis_twd > 1e-9 else 0.0
        weight_pct = (mv_twd / current_total_value_twd) if current_total_value_twd > 1e-9 else 0.0

        total_realized_pnl_twd += pos.realized_pnl_twd
        total_unrealized_pnl_twd += unrealized_twd
        total_dividends_twd += pos.total_dividends_twd

        asset_summaries.append(
            AssetPositionSummary(
                ticker=pos.ticker,
                name=pos.name,
                market=pos.market,
                currency=pos.currency,
                current_shares=round(pos.shares, 6),
                avg_cost_local=round(avg_cost_local, 4),
                latest_price_local=round(latest_px, 4),
                market_value_twd=round(mv_twd, 2),
                unrealized_pnl_twd=round(unrealized_twd, 2),
                unrealized_pnl_pct=round(unrealized_pct, 6),
                realized_pnl_twd=round(pos.realized_pnl_twd, 2),
                total_dividends_twd=round(pos.total_dividends_twd, 2),
                weight_pct=round(max(0.0, weight_pct), 6),
            )
        )

    asset_summaries.sort(key=lambda a: (a.market_value_twd, a.realized_pnl_twd), reverse=True)

    # Duration & annualized return metrics
    d_start = date.fromisoformat(first_event_date)
    d_end = date.fromisoformat(resolved_as_of)
    total_days = max(0, (d_end - d_start).days)
    total_years = total_days / 365.25 if total_days > 0 else 0.0

    net_total_pnl_twd = current_total_value_twd - cumulative_net_principal_twd
    total_return_pct = (
        net_total_pnl_twd / cumulative_net_principal_twd
        if cumulative_net_principal_twd > 1e-9
        else (final_point.unit_nav - 1.0)
    )

    end_nav = final_point.unit_nav
    end_bm_nav = final_point.benchmark_nav
    if total_days >= 1 and end_nav > 0.0:
        twr_annualized = float((end_nav ** (365.25 / total_days)) - 1.0)
    else:
        twr_annualized = float(end_nav - 1.0)

    if total_days >= 1 and end_bm_nav > 0.0:
        benchmark_twr_annualized = float((end_bm_nav ** (365.25 / total_days)) - 1.0)
    else:
        benchmark_twr_annualized = float(end_bm_nav - 1.0)

    # Exact XIRR including terminal portfolio value
    xirr_flows_with_terminal = [*xirr_cash_flows, (resolved_as_of, current_total_value_twd)]
    xirr_annualized = compute_xirr(xirr_flows_with_terminal)

    # Daily TWR return volatility & Sharpe
    nav_vals = np.array([p.unit_nav for p in nav_series], dtype=np.float64)
    if len(nav_vals) >= 3:
        prev_vals = nav_vals[:-1]
        valid_mask = prev_vals > 1e-12
        daily_rets = (nav_vals[1:][valid_mask] / prev_vals[valid_mask]) - 1.0
        if len(daily_rets) >= 2:
            vol_ann = float(np.std(daily_rets, ddof=1) * math.sqrt(252.0))
        else:
            vol_ann = 0.0
    else:
        vol_ann = 0.0

    sharpe = float((twr_annualized - risk_free_rate) / vol_ann) if vol_ann > 1e-9 else 0.0
    mdd_period_str = f"{mdd_peak_date} ~ {mdd_trough_date}" if max_drawdown < -1e-9 else "無回撤"

    # Calendar Year Breakdown
    by_year: Dict[int, List[HistoricalNavPoint]] = defaultdict(list)
    for pt in nav_series:
        by_year[int(pt.date[:4])].append(pt)

    annual_breakdown: List[AnnualPerformanceRow] = []
    prev_year_end_nav = 1.0
    prev_year_end_bm = 1.0
    for yr in sorted(by_year.keys()):
        pts = by_year[yr]
        yr_start_nav = prev_year_end_nav
        yr_end_nav = pts[-1].unit_nav
        yr_bm_start = prev_year_end_bm
        yr_bm_end = pts[-1].benchmark_nav

        yr_twr = (yr_end_nav / yr_start_nav) - 1.0 if yr_start_nav > 1e-12 else 0.0
        yr_bm_ret = (yr_bm_end / yr_bm_start) - 1.0 if yr_bm_start > 1e-12 else 0.0
        yr_net_contrib = sum(p.external_cash_flow_twd for p in pts)

        annual_breakdown.append(
            AnnualPerformanceRow(
                year=yr,
                start_nav=round(yr_start_nav, 6),
                end_nav=round(yr_end_nav, 6),
                annual_twr_pct=round(yr_twr, 6),
                benchmark_annual_pct=round(yr_bm_ret, 6),
                excess_return_pct=round(yr_twr - yr_bm_ret, 6),
                net_contribution_twd=round(yr_net_contrib, 2),
                year_end_value_twd=round(pts[-1].post_flow_value_twd, 2),
            )
        )
        prev_year_end_nav = yr_end_nav
        prev_year_end_bm = yr_bm_end

    diagnosis = _build_attribution_diagnosis(
        total_days=total_days,
        twr_annualized=twr_annualized,
        xirr_annualized=xirr_annualized,
    )

    return HistoricalPortfolioReport(
        first_event_date=first_event_date,
        as_of_date=resolved_as_of,
        total_days=total_days,
        total_years=round(total_years, 4),
        current_total_value_twd=round(current_total_value_twd, 2),
        current_cash_twd=round(current_cash_twd, 2),
        cumulative_net_principal_twd=round(cumulative_net_principal_twd, 2),
        realized_pnl_twd=round(total_realized_pnl_twd, 2),
        unrealized_pnl_twd=round(total_unrealized_pnl_twd, 2),
        total_dividends_twd=round(total_dividends_twd, 2),
        total_fees_and_taxes_twd=round(total_fees_and_taxes_twd, 2),
        net_total_pnl_twd=round(net_total_pnl_twd, 2),
        total_return_pct=round(total_return_pct, 6),
        twr_annualized=round(twr_annualized, 6),
        xirr_annualized=round(xirr_annualized, 6) if xirr_annualized is not None else None,
        benchmark_ticker=bm_ticker_std,
        benchmark_twr_annualized=round(benchmark_twr_annualized, 6),
        portfolio_volatility_ann=round(vol_ann, 6),
        portfolio_sharpe=round(sharpe, 4),
        portfolio_max_drawdown=round(max_drawdown, 6),
        max_drawdown_period=mdd_period_str,
        nav_series=nav_series,
        annual_breakdown=annual_breakdown,
        asset_summaries=asset_summaries,
        split_mismatch_alerts=split_mismatch_alerts,
        attribution_diagnosis=diagnosis,
    )
