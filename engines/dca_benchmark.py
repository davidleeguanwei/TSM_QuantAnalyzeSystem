"""Event-driven Multi-Asset Dollar-Cost Averaging (DCA) Buy & Hold Benchmark Engine.

Strict institutional accounting rules (zero Adj-Close approximation):
1. Uses raw (unadjusted) market prices + independent historical Dividends & Stock Splits.
2. Daily event-driven accounting:
   - Stock splits adjust raw share counts on split date.
   - Ex-dividend date computes cash dividend = shares * div_per_share * (1 - tax_rate),
     queued for payout after `dividend_pay_delay_days` trading days (zero look-ahead).
   - Holiday / non-trading day handling rolls scheduled `investment_day` forward to the
     next valid trading day and logs every rollover.
   - Buy fees are explicitly tracked and included in `total_invested_capital` (external
     principal including fees), alongside `net_stock_cost` (pure share purchase cost).
   - Supports both `fee_mode="inclusive"` (deduct fee inside fixed budget) and
     `fee_mode="exclusive"` (add fee on top of fixed budget).
   - Supports `allow_fractional=True/False`; unspent external leftover cash rolls forward
     in `cash_balance` without prematurely inflating `total_invested_capital`.
   - Real DRIP (Dividend Reinvestment) buys shares of the originating asset (subject to
     buy fees) either immediately on payment date or merged into the next DCA date, and
     NEVER inflates `total_invested_capital`.
3. Outputs exact XIRR (Money-Weighted Return), TWRR (Time-Weighted Return), MDD, Sharpe,
   full daily equity curve (`Date`, `Cumulative_Principal`, `Total_Portfolio_Value`,
   `Holdings_Detail`), and Markdown/DataFrame reports for direct TSM strategy comparison.
"""

from __future__ import annotations

import calendar
import logging
import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import brentq

from models.schemas import MarketType
from services.raw_dividend_fetcher import RawAssetHistory, RawMarketBar

logger = logging.getLogger(__name__)

FeeModeType = Literal["inclusive", "exclusive"]
ExecPriceType = Literal["close", "open"]


class DCAConfig(BaseModel):
    """Configurable parameters for Multi-Asset DCA Buy & Hold benchmark backtest."""

    start_date: str = Field(..., description="回測起始日 YYYY-MM-DD")
    end_date: str = Field(..., description="回測結束日 YYYY-MM-DD")
    market: MarketType = Field(default="TW")
    allocation: Dict[str, float] = Field(
        ...,
        description="標的與權重字典，例如 {'0050.TW': 0.6, '0056.TW': 0.4}，總和必須為 1.0",
    )
    monthly_contribution: float = Field(..., gt=0.0, description="每月固定投入總預算金額")
    investment_day: int = Field(default=10, ge=1, le=31, description="每月固定扣款日 (1~31)")
    buy_fee_rate: float = Field(default=0.001425, ge=0.0, description="買入手續費率")
    fee_discount: float = Field(default=1.0, gt=0.0, le=1.0, description="手續費折數 (如 0.6 代表 6 折)")
    min_fee: float = Field(default=1.0, ge=0.0, description="單筆最低手續費 (台股零股常用 1 元，整張 20 元)")
    fee_mode: FeeModeType = Field(
        default="inclusive",
        description="inclusive: 預算內扣手續費 (固定扣款額含費); exclusive: 預算外加手續費",
    )
    allow_fractional: bool = Field(default=True, description="是否允許零股/碎股交易")
    dividend_tax_rate: float = Field(default=0.0, ge=0.0, lt=1.0, description="股息預扣稅率 (美股可設 0.30)")
    dividend_pay_delay_days: Optional[int] = Field(
        default=None,
        ge=0,
        description="除息日至股息發放日之交易日延遲 (預設台股 21 交易日，美股 14 交易日)",
    )
    reinvest_immediately: bool = Field(
        default=True,
        description="True: 股息發放日立即再投入原標的; False: 併入下一次定期定額扣款日再投入",
    )
    execution_price: ExecPriceType = Field(default="close", description="成交價格基準 ('close' 或 'open')")
    risk_free_rate: Optional[float] = Field(
        default=None,
        description="年化無風險利率 (預設台股 0.015，美股 0.040)",
    )

    @model_validator(mode="after")
    def _validate_config(self) -> "DCAConfig":
        if not self.allocation:
            raise ValueError("allocation 不可為空。")
        for sym, w in self.allocation.items():
            if not sym or not sym.strip():
                raise ValueError("allocation 不可包含空白代號。")
            if not np.isfinite(w) or w <= 0.0:
                raise ValueError(f"標的 {sym} 權重必須大於 0，目前為 {w}。")
        total_w = float(sum(self.allocation.values()))
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"allocation 權重總和必須等於 1.0 (容許誤差 1e-6)，目前總和為 {total_w:.8f}。")

        s_dt = date.fromisoformat(self.start_date)
        e_dt = date.fromisoformat(self.end_date)
        if e_dt <= s_dt:
            raise ValueError(f"end_date ({self.end_date}) 必須晚於 start_date ({self.start_date})。")
        return self

    @property
    def effective_fee_rate(self) -> float:
        return self.buy_fee_rate * self.fee_discount

    @property
    def effective_pay_delay(self) -> int:
        if self.dividend_pay_delay_days is not None:
            return self.dividend_pay_delay_days
        return 21 if self.market == "TW" else 14

    @property
    def effective_rf(self) -> float:
        if self.risk_free_rate is not None:
            return self.risk_free_rate
        return 0.015 if self.market == "TW" else 0.040


class DCATransaction(BaseModel):
    """Single executed transaction record (external DCA buy or DRIP dividend reinvestment)."""

    date: str
    event_type: Literal["DCA_BUY", "DRIP_BUY"]
    ticker: str
    price: float
    shares_bought: float
    stock_cost: float
    fee: float
    total_outflow: float
    external_principal_added: float
    dividend_cash_used: float
    note: str = ""


class DividendEventRecord(BaseModel):
    """Single cash dividend accounting event from ex-dividend date to payout date."""

    ticker: str
    ex_date: str
    pay_date: str
    shares_at_ex_date: float
    dividend_per_share: float
    gross_amount: float
    tax_amount: float
    net_amount: float
    is_paid_within_window: bool


class HoldingSnapshot(BaseModel):
    """Per-asset holding detail at a given point in time."""

    shares: float
    price: float
    market_value: float


class DCADailyPoint(BaseModel):
    """Daily equity curve point ready for DataFrame export and TSM comparison charts."""

    date: str
    cumulative_principal: float = Field(..., description="累積外部投入總本金（含買入手續費）")
    net_stock_cost: float = Field(..., description="外部資金純淨股票買入成本（不含手續費）")
    total_portfolio_value: float = Field(..., description="總資產價值（持股總市值 + 帳戶現金 + 應收未發股息）")
    holdings_value: float = Field(..., description="當日持股總市值")
    cash_balance: float = Field(..., description="當日帳戶剩餘現金（未投入外部零頭 + 未再投入股息）")
    cumulative_dividends_net: float = Field(..., description="累積實領淨現金股息（含已再投入）")
    twrr_index: float = Field(..., description="時間加權報酬淨值指數 (初始=1.0)")
    holdings_detail: Dict[str, HoldingSnapshot] = Field(default_factory=dict)


class DCAAssetSummary(BaseModel):
    """Per-asset ending summary breakdown."""

    ticker: str
    name: str
    target_weight: float
    ending_shares: float
    ending_price: float
    ending_market_value: float
    external_principal_invested: float
    net_stock_cost: float
    total_fees_paid: float
    net_dividends_received: float
    drip_reinvested_amount: float
    ending_idle_cash: float


class DCASummaryMetrics(BaseModel):
    """Core financial accounting & performance summary for DCA Buy & Hold."""

    start_date: str
    end_date: str
    trading_days: int
    dca_executions: int
    total_invested_capital: float = Field(..., description="累積外部投入總本金（含買入手續費，不含閒置未投入現金）")
    net_stock_cost: float = Field(..., description="外部資金純淨股票買入成本（不含買入手續費）")
    total_external_fees: float = Field(..., description="外部資金買入所支付之手續費總額")
    total_drip_fees: float = Field(..., description="股息再投入所支付之手續費總額")
    total_fees_paid: float = Field(..., description="總買入手續費（外部 + 股息再投入）")
    total_dividends_gross: float = Field(..., description="累積現金股息總額（稅前）")
    total_dividend_tax: float = Field(..., description="累積股息預扣稅額")
    total_dividends_net: float = Field(..., description="累積獲得淨現金股息總額（含已再投入部分）")
    total_drip_reinvested: float = Field(..., description="累積股息實際再投入金額（含再投入手續費）")
    ending_holdings_value: float = Field(..., description="期末持股總市值")
    ending_external_idle_cash: float = Field(..., description="期末未投入市場之外部零頭現金")
    ending_dividend_cash: float = Field(..., description="期末尚未再投入之股息現金")
    ending_pending_dividends: float = Field(..., description="已除息但期末尚未發放之應收淨股息")
    ending_cash_balance: float = Field(..., description="期末帳戶總現金（外部零頭 + 股息現金）")
    final_portfolio_value: float = Field(..., description="最終總資產價值（期末持股總市值 + 帳戶總現金 + 應收未發股息）")
    net_profit: float = Field(..., description="總淨損益金額（扣除外部投入本金與未投入外部現金後之純損益）")
    total_roi_pct: float = Field(..., description="總報酬率 Total ROI (%) = 總淨損益 / 累積外部投入總本金")
    xirr: float = Field(..., description="年化內部報酬率 XIRR (Money-Weighted Return)")
    twrr_total: float = Field(..., description="累積時間加權報酬率 TWRR")
    twrr_annualized: float = Field(..., description="年化時間加權報酬率 (Annualized TWRR)")
    max_drawdown: float = Field(..., description="最大回撤 MDD (基於 TWRR 淨值曲線)")
    sharpe_ratio: float = Field(..., description="年化夏普比率 (基於 TWRR 日報酬序列)")


class DCABacktestReport(BaseModel):
    """Complete DCA benchmark backtest report."""

    config: DCAConfig
    summary: DCASummaryMetrics
    asset_summaries: List[DCAAssetSummary] = Field(default_factory=list)
    daily_curve: List[DCADailyPoint] = Field(default_factory=list)
    transactions: List[DCATransaction] = Field(default_factory=list)
    dividend_events: List[DividendEventRecord] = Field(default_factory=list)
    schedule_logs: List[str] = Field(default_factory=list)

    def to_equity_dataframe(self) -> pd.DataFrame:
        """Export structured daily equity curve DataFrame with exact required column names."""
        rows = []
        for pt in self.daily_curve:
            rows.append(
                {
                    "Date": pt.date,
                    "Cumulative_Principal": pt.cumulative_principal,
                    "Net_Stock_Cost": pt.net_stock_cost,
                    "Total_Portfolio_Value": pt.total_portfolio_value,
                    "Holdings_Value": pt.holdings_value,
                    "Cash_Balance": pt.cash_balance,
                    "Cumulative_Dividends_Net": pt.cumulative_dividends_net,
                    "TWRR_Index": pt.twrr_index,
                    "Holdings_Detail": {
                        t: snap.model_dump() for t, snap in pt.holdings_detail.items()
                    },
                }
            )
        return pd.DataFrame(rows)


@dataclass
class _PendingDividend:
    ticker: str
    ex_date: str
    pay_idx: int
    pay_date_str: str
    shares_at_ex: float
    div_per_share: float
    gross_amount: float
    tax_amount: float
    net_amount: float


def compute_buy_fee(stock_cost: float, effective_rate: float, min_fee: float) -> float:
    """Compute exact broker buy fee with minimum fee floor (0 if stock_cost <= 0)."""
    if stock_cost <= 0.0:
        return 0.0
    if effective_rate <= 0.0 and min_fee <= 0.0:
        return 0.0
    raw_fee = stock_cost * effective_rate
    return float(max(min_fee, raw_fee)) if (effective_rate > 0.0 or min_fee > 0.0) else 0.0


def _execute_buy_math(
    available_budget: float,
    price: float,
    effective_rate: float,
    min_fee: float,
    fee_mode: FeeModeType,
    allow_fractional: bool,
) -> Tuple[float, float, float]:
    """Solve (shares_bought, stock_cost, fee) given budget, price, fee rules, and fractional mode.

    - fee_mode == 'inclusive': guarantees `stock_cost + fee <= available_budget`.
    - fee_mode == 'exclusive': buys up to `available_budget` of stock; fee is charged on top.
    """
    if available_budget <= 0.0 or price <= 0.0:
        return 0.0, 0.0, 0.0

    if fee_mode == "exclusive":
        if allow_fractional:
            shares = available_budget / price
        else:
            shares = float(math.floor(available_budget / price))
        if shares <= 0.0:
            return 0.0, 0.0, 0.0
        stock_cost = shares * price
        fee = compute_buy_fee(stock_cost, effective_rate, min_fee)
        return shares, stock_cost, fee

    # fee_mode == "inclusive": stock_cost + max(min_fee, stock_cost * effective_rate) <= available_budget
    if effective_rate <= 0.0 and min_fee <= 0.0:
        shares = (available_budget / price) if allow_fractional else float(math.floor(available_budget / price))
        if shares <= 0.0:
            return 0.0, 0.0, 0.0
        return shares, shares * price, 0.0

    # Candidate 1: proportional fee regime (stock_cost * effective_rate >= min_fee)
    max_cost_prop = available_budget / (1.0 + effective_rate)
    # Candidate 2: min_fee regime (stock_cost + min_fee <= available_budget)
    max_cost_min = available_budget - min_fee
    if max_cost_min <= 0.0:
        return 0.0, 0.0, 0.0

    # Actual feasible max stock cost is the smaller of the two constraints
    max_feasible_cost = min(max_cost_prop, max_cost_min)
    if max_feasible_cost <= 0.0:
        return 0.0, 0.0, 0.0

    if allow_fractional:
        shares = max_feasible_cost / price
        stock_cost = shares * price
        fee = compute_buy_fee(stock_cost, effective_rate, min_fee)
        # Guard against floating-point overshoot by 1e-12
        if stock_cost + fee > available_budget + 1e-9:
            stock_cost = max(0.0, available_budget - fee)
            shares = stock_cost / price
        return shares, stock_cost, fee

    # Integer shares: floor and verify exact inequality
    shares_int = int(math.floor(max_feasible_cost / price))
    while shares_int > 0:
        cost = shares_int * price
        fee = compute_buy_fee(cost, effective_rate, min_fee)
        if cost + fee <= available_budget + 1e-9:
            return float(shares_int), cost, fee
        shares_int -= 1
    return 0.0, 0.0, 0.0


def resolve_dca_schedule(
    trading_dates: Sequence[str],
    start_date: str,
    end_date: str,
    investment_day: int,
) -> Tuple[Dict[str, str], List[str]]:
    """Map each scheduled monthly investment day to the first valid trading date >= target date.

    Returns (exec_date_to_note, schedule_logs).
    """
    if not trading_dates:
        return {}, []

    s_dt = date.fromisoformat(start_date)
    e_dt = date.fromisoformat(end_date)
    exec_map: Dict[str, str] = {}
    logs: List[str] = []

    y, m = s_dt.year, s_dt.month
    while (y, m) <= (e_dt.year, e_dt.month):
        last_dom = calendar.monthrange(y, m)[1]
        clamped_day = min(investment_day, last_dom)
        target_dt = date(y, m, clamped_day)

        if s_dt <= target_dt <= e_dt:
            target_str = target_dt.isoformat()
            # Find first trading date >= target_str
            matched: Optional[str] = None
            for td in trading_dates:
                if td >= target_str:
                    matched = td
                    break

            if matched is None:
                logs.append(f"跳過 {target_str}：回測結束日 {end_date} 前已無後續有效交易日。")
            else:
                if matched != target_str:
                    cross_month = matched[:7] != target_str[:7]
                    tag = "跨月順延" if cross_month else "假日順延"
                    note = f"原定 {target_str} 非交易日，{tag}至 {matched}"
                    logs.append(note)
                else:
                    note = f"如期於 {matched} 執行扣款"
                if matched in exec_map:
                    exec_map[matched] = f"{exec_map[matched]}；{note}"
                else:
                    exec_map[matched] = note

        if m == 12:
            y += 1
            m = 1
        else:
            m += 1

    return exec_map, logs


def compute_xirr(cashflows: Sequence[Tuple[str, float]]) -> float:
    """Compute exact annualized Money-Weighted Internal Rate of Return (XIRR, Act/365).

    Cashflows are (YYYY-MM-DD, amount) where investments are negative and terminal value is positive.
    """
    if len(cashflows) < 2:
        return 0.0
    parsed = [(date.fromisoformat(d), float(cf)) for d, cf in cashflows if abs(cf) > 1e-12]
    if len(parsed) < 2:
        return 0.0
    if not (any(cf < 0.0 for _, cf in parsed) and any(cf > 0.0 for _, cf in parsed)):
        return 0.0

    t0 = parsed[0][0]
    years = np.asarray([(d - t0).days / 365.0 for d, _ in parsed], dtype=np.float64)
    amounts = np.asarray([cf for _, cf in parsed], dtype=np.float64)

    if float(np.max(years)) <= 0.0:
        return 0.0

    def _npv(rate: float) -> float:
        return float(np.sum(amounts / ((1.0 + rate) ** years)))

    # Bracket search for root in (-0.9999, 100.0)
    low, high = -0.9999, 10.0
    try:
        f_low = _npv(low)
        f_high = _npv(high)
        while f_low * f_high > 0 and high < 1000.0:
            high *= 2.0
            f_high = _npv(high)
        if f_low * f_high <= 0:
            raw_root = brentq(_npv, low, high, xtol=1e-9, maxiter=200)
            return float(raw_root[0] if isinstance(raw_root, tuple) else raw_root)
    except Exception:
        pass
    return 0.0


def run_dca_benchmark(
    histories: Dict[str, RawAssetHistory],
    config: DCAConfig,
) -> DCABacktestReport:
    """Run strict daily event-driven Multi-Asset DCA Buy & Hold backtest."""
    tickers = list(config.allocation.keys())

    # Build unified sorted trading calendar across all assets within [start_date, end_date]
    bars_by_ticker: Dict[str, Dict[str, RawMarketBar]] = {}
    split_adjusted_flags: Dict[str, bool] = {}
    all_dates_set: set[str] = set()
    names_by_ticker: Dict[str, str] = {}

    for sym in tickers:
        hist = histories.get(sym)
        if hist is None or not hist.bars:
            raise ValueError(f"缺少標的 {sym} 的未還原歷史價格資料，無法執行 DCA 回測。")
        names_by_ticker[sym] = hist.name
        split_adjusted_flags[sym] = bool(hist.prices_are_split_adjusted)
        filtered = {
            b.date: b
            for b in hist.bars
            if config.start_date <= b.date <= config.end_date
        }
        if not filtered:
            raise ValueError(f"標的 {sym} 在 [{config.start_date}, {config.end_date}] 區間內無有效交易日資料。")
        bars_by_ticker[sym] = filtered
        all_dates_set.update(filtered.keys())

    trading_dates = sorted(all_dates_set)
    n_days = len(trading_dates)

    # Forward-fill last known price for holidays on individual assets (multi-market safety)
    last_known_bar: Dict[str, Optional[RawMarketBar]] = {t: None for t in tickers}

    # Resolve monthly DCA execution schedule with holiday rollover
    dca_schedule, schedule_logs = resolve_dca_schedule(
        trading_dates=trading_dates,
        start_date=config.start_date,
        end_date=config.end_date,
        investment_day=config.investment_day,
    )

    # Per-ticker accounting state
    shares_held: Dict[str, float] = {t: 0.0 for t in tickers}
    external_idle_cash: Dict[str, float] = {t: 0.0 for t in tickers}
    dividend_cash_pool: Dict[str, float] = {t: 0.0 for t in tickers}

    ext_principal_by_ticker: Dict[str, float] = {t: 0.0 for t in tickers}
    net_cost_by_ticker: Dict[str, float] = {t: 0.0 for t in tickers}
    fees_by_ticker: Dict[str, float] = {t: 0.0 for t in tickers}
    div_net_by_ticker: Dict[str, float] = {t: 0.0 for t in tickers}
    drip_amt_by_ticker: Dict[str, float] = {t: 0.0 for t in tickers}

    total_invested_capital = 0.0
    total_net_stock_cost = 0.0
    total_external_fees = 0.0
    total_drip_fees = 0.0
    total_dividends_gross = 0.0
    total_dividend_tax = 0.0
    total_dividends_net = 0.0
    total_drip_reinvested = 0.0
    dca_executions = 0

    pending_dividends: List[_PendingDividend] = []
    dividend_events: List[DividendEventRecord] = []
    transactions: List[DCATransaction] = []
    xirr_cashflows: List[Tuple[str, float]] = []

    daily_curve: List[DCADailyPoint] = []
    twrr_daily_returns: List[float] = []
    twrr_index = 1.0
    prev_total_invested_nav = 0.0  # holdings + dividend_cash + pending_dividends (excludes idle unspent external cash)

    eff_rate = config.effective_fee_rate
    pay_delay = config.effective_pay_delay

    for idx, dt_str in enumerate(trading_dates):
        # Update last known bars for today
        for t in tickers:
            bar = bars_by_ticker[t].get(dt_str)
            if bar is not None:
                last_known_bar[t] = bar

        # Step 1: Process Stock Splits ONLY when input prices are NOT already split-adjusted
        # (yfinance auto_adjust=False returns split-adjusted Close & Dividends; multiplying again would 4x shares!)
        for t in tickers:
            if not split_adjusted_flags[t]:
                bar = bars_by_ticker[t].get(dt_str)
                if bar is not None and bar.stock_split > 0.0 and shares_held[t] > 0.0:
                    shares_held[t] *= bar.stock_split

        # Step 2: Process Ex-Dividend Events (strictly scheduled for future Payment Date)
        for t in tickers:
            bar = bars_by_ticker[t].get(dt_str)
            if bar is not None and bar.dividend > 0.0 and shares_held[t] > 0.0:
                gross_div = shares_held[t] * bar.dividend
                tax_div = gross_div * config.dividend_tax_rate
                net_div = gross_div - tax_div
                pay_idx = idx + pay_delay
                paid_within = pay_idx < n_days
                pay_date_str = trading_dates[pay_idx] if paid_within else f">{config.end_date}"

                pending_dividends.append(
                    _PendingDividend(
                        ticker=t,
                        ex_date=dt_str,
                        pay_idx=pay_idx,
                        pay_date_str=pay_date_str,
                        shares_at_ex=shares_held[t],
                        div_per_share=bar.dividend,
                        gross_amount=gross_div,
                        tax_amount=tax_div,
                        net_amount=net_div,
                    )
                )
                dividend_events.append(
                    DividendEventRecord(
                        ticker=t,
                        ex_date=dt_str,
                        pay_date=pay_date_str,
                        shares_at_ex_date=round(shares_held[t], 6),
                        dividend_per_share=round(bar.dividend, 6),
                        gross_amount=round(gross_div, 4),
                        tax_amount=round(tax_div, 4),
                        net_amount=round(net_div, 4),
                        is_paid_within_window=paid_within,
                    )
                )

        # Step 3: Process Dividend Payouts arriving today (Payment Date)
        still_pending: List[_PendingDividend] = []
        for pdiv in pending_dividends:
            if pdiv.pay_idx <= idx:
                dividend_cash_pool[pdiv.ticker] += pdiv.net_amount
                total_dividends_gross += pdiv.gross_amount
                total_dividend_tax += pdiv.tax_amount
                total_dividends_net += pdiv.net_amount
                div_net_by_ticker[pdiv.ticker] += pdiv.net_amount

                # Immediate DRIP reinvestment on payment date (NEVER adds to external principal!)
                if config.reinvest_immediately and dividend_cash_pool[pdiv.ticker] > 0.0:
                    t = pdiv.ticker
                    bar = last_known_bar[t]
                    if bar is not None:
                        px = bar.open if config.execution_price == "open" else bar.close
                        # DRIP always uses inclusive fee mode so it never draws external cash
                        sh, cost, fee = _execute_buy_math(
                            available_budget=dividend_cash_pool[t],
                            price=px,
                            effective_rate=eff_rate,
                            min_fee=config.min_fee,
                            fee_mode="inclusive",
                            allow_fractional=config.allow_fractional,
                        )
                        if sh > 0.0:
                            outflow = cost + fee
                            shares_held[t] += sh
                            dividend_cash_pool[t] = max(0.0, dividend_cash_pool[t] - outflow)
                            total_drip_fees += fee
                            fees_by_ticker[t] += fee
                            total_drip_reinvested += outflow
                            drip_amt_by_ticker[t] += outflow
                            transactions.append(
                                DCATransaction(
                                    date=dt_str,
                                    event_type="DRIP_BUY",
                                    ticker=t,
                                    price=round(px, 6),
                                    shares_bought=round(sh, 6),
                                    stock_cost=round(cost, 4),
                                    fee=round(fee, 4),
                                    total_outflow=round(outflow, 4),
                                    external_principal_added=0.0,
                                    dividend_cash_used=round(outflow, 4),
                                    note=f"除息日 {pdiv.ex_date} 股息發放再投入 (不計入外部本金)",
                                )
                            )
            else:
                still_pending.append(pdiv)
        pending_dividends = still_pending

        # Step 4: Execute Scheduled Monthly DCA Contribution
        day_external_inflow = 0.0
        if dt_str in dca_schedule:
            dca_executions += 1
            sched_note = dca_schedule[dt_str]
            for t in tickers:
                bar = last_known_bar[t]
                if bar is None:
                    continue
                px = bar.open if config.execution_price == "open" else bar.close
                period_budget = config.monthly_contribution * config.allocation[t]

                # Add new monthly external budget into ticker's external cash bucket
                external_idle_cash[t] += period_budget

                # Merge accumulated dividend cash if reinvest_immediately=False (or leftover div cash)
                div_avail = dividend_cash_pool[t] if (not config.reinvest_immediately) else 0.0
                combined_budget = external_idle_cash[t] + div_avail

                sh, cost, fee = _execute_buy_math(
                    available_budget=combined_budget,
                    price=px,
                    effective_rate=eff_rate,
                    min_fee=config.min_fee,
                    fee_mode=config.fee_mode,
                    allow_fractional=config.allow_fractional,
                )
                if sh > 0.0:
                    total_outflow = cost + fee
                    # Use dividend cash first (never counts as external principal)
                    div_used = min(div_avail, total_outflow)
                    ext_used = max(0.0, total_outflow - div_used)

                    # Update pools
                    if div_used > 0.0:
                        dividend_cash_pool[t] = max(0.0, dividend_cash_pool[t] - div_used)
                        total_drip_reinvested += div_used
                        drip_amt_by_ticker[t] += div_used

                    if config.fee_mode == "inclusive":
                        external_idle_cash[t] = max(0.0, external_idle_cash[t] - ext_used)
                    else:
                        # In exclusive mode, stock_cost comes from budget and fee is paid externally on top
                        ext_stock_from_budget = max(0.0, cost - div_used)
                        external_idle_cash[t] = max(0.0, external_idle_cash[t] - ext_stock_from_budget)

                    # Proportionally split fee & stock cost between external vs dividend cash
                    ext_ratio = (ext_used / total_outflow) if total_outflow > 0.0 else 1.0
                    ext_fee = fee * ext_ratio
                    drip_fee = fee - ext_fee
                    ext_stock_cost = ext_used - ext_fee

                    shares_held[t] += sh
                    total_invested_capital += ext_used
                    total_net_stock_cost += ext_stock_cost
                    total_external_fees += ext_fee
                    total_drip_fees += drip_fee

                    ext_principal_by_ticker[t] += ext_used
                    net_cost_by_ticker[t] += ext_stock_cost
                    fees_by_ticker[t] += fee
                    day_external_inflow += ext_used

                    transactions.append(
                        DCATransaction(
                            date=dt_str,
                            event_type="DCA_BUY",
                            ticker=t,
                            price=round(px, 6),
                            shares_bought=round(sh, 6),
                            stock_cost=round(cost, 4),
                            fee=round(fee, 4),
                            total_outflow=round(total_outflow, 4),
                            external_principal_added=round(ext_used, 4),
                            dividend_cash_used=round(div_used, 4),
                            note=sched_note,
                        )
                    )

        if day_external_inflow > 0.0:
            xirr_cashflows.append((dt_str, -day_external_inflow))

        # Step 5: End-of-Day Valuation & TWRR Chaining
        holdings_val = 0.0
        holdings_detail: Dict[str, HoldingSnapshot] = {}
        for t in tickers:
            bar = last_known_bar[t]
            px = bar.close if bar is not None else 0.0
            mv = shares_held[t] * px
            holdings_val += mv
            holdings_detail[t] = HoldingSnapshot(
                shares=round(shares_held[t], 6),
                price=round(px, 6),
                market_value=round(mv, 4),
            )

        ext_idle_total = sum(external_idle_cash.values())
        div_cash_total = sum(dividend_cash_pool.values())
        pending_div_total = sum(p.net_amount for p in pending_dividends)
        cash_balance_total = ext_idle_total + div_cash_total

        # Deployed NAV (holdings + dividend cash + receivable dividends) for exact TWRR
        deployed_nav = holdings_val + div_cash_total + pending_div_total
        denom = prev_total_invested_nav + day_external_inflow
        if denom > 1e-9:
            day_twrr = (deployed_nav / denom) - 1.0
        else:
            day_twrr = 0.0
        twrr_daily_returns.append(float(day_twrr))
        twrr_index *= 1.0 + day_twrr
        prev_total_invested_nav = deployed_nav

        total_portfolio_value = holdings_val + cash_balance_total + pending_div_total

        daily_curve.append(
            DCADailyPoint(
                date=dt_str,
                cumulative_principal=round(total_invested_capital, 4),
                net_stock_cost=round(total_net_stock_cost, 4),
                total_portfolio_value=round(total_portfolio_value, 4),
                holdings_value=round(holdings_val, 4),
                cash_balance=round(cash_balance_total, 4),
                cumulative_dividends_net=round(total_dividends_net, 4),
                twrr_index=round(twrr_index, 6),
                holdings_detail=holdings_detail,
            )
        )

    # Final terminal valuation for XIRR & ROI (strictly matching deployed external principal)
    end_holdings_val = daily_curve[-1].holdings_value if daily_curve else 0.0
    end_ext_idle = sum(external_idle_cash.values())
    end_div_cash = sum(dividend_cash_pool.values())
    end_pending_div = sum(p.net_amount for p in pending_dividends)
    end_cash_balance = end_ext_idle + end_div_cash
    final_portfolio_value = end_holdings_val + end_cash_balance + end_pending_div

    # Deployed terminal value excludes uninvested external idle cash so ROI & XIRR have zero distortion
    deployed_terminal_value = end_holdings_val + end_div_cash + end_pending_div
    net_profit = deployed_terminal_value - total_invested_capital
    total_roi_pct = (net_profit / total_invested_capital) if total_invested_capital > 0.0 else 0.0

    if daily_curve and deployed_terminal_value > 0.0:
        xirr_cashflows.append((daily_curve[-1].date, deployed_terminal_value))
    xirr_val = compute_xirr(xirr_cashflows)

    # TWRR, MDD, Sharpe computed on active invested days (once first DCA executed)
    twrr_arr = np.asarray(twrr_daily_returns, dtype=np.float64)
    first_active_idx = next((i for i, pt in enumerate(daily_curve) if pt.cumulative_principal > 0.0), 0)
    active_twrr = twrr_arr[first_active_idx:]
    active_days = len(active_twrr)

    twrr_total = float(twrr_index - 1.0)
    twrr_ann = float((twrr_index ** (252.0 / max(active_days, 1))) - 1.0) if twrr_index > 0.0 else -1.0

    if active_days >= 2:
        eq_arr = np.cumprod(1.0 + active_twrr)
        eq_arr = np.concatenate([[1.0], eq_arr])
        run_max = np.maximum.accumulate(eq_arr)
        mdd = float(np.min((eq_arr - run_max) / run_max))
        rf_daily = config.effective_rf / 252.0
        excess_twrr = active_twrr - rf_daily
        vol_ann = float(np.std(active_twrr, ddof=1) * np.sqrt(252.0))
        sharpe = float((np.mean(excess_twrr) * 252.0) / vol_ann) if vol_ann > 1e-12 else 0.0
    else:
        mdd = 0.0
        sharpe = 0.0

    summary = DCASummaryMetrics(
        start_date=daily_curve[0].date if daily_curve else config.start_date,
        end_date=daily_curve[-1].date if daily_curve else config.end_date,
        trading_days=n_days,
        dca_executions=dca_executions,
        total_invested_capital=round(total_invested_capital, 2),
        net_stock_cost=round(total_net_stock_cost, 2),
        total_external_fees=round(total_external_fees, 2),
        total_drip_fees=round(total_drip_fees, 2),
        total_fees_paid=round(total_external_fees + total_drip_fees, 2),
        total_dividends_gross=round(total_dividends_gross, 2),
        total_dividend_tax=round(total_dividend_tax, 2),
        total_dividends_net=round(total_dividends_net, 2),
        total_drip_reinvested=round(total_drip_reinvested, 2),
        ending_holdings_value=round(end_holdings_val, 2),
        ending_external_idle_cash=round(end_ext_idle, 2),
        ending_dividend_cash=round(end_div_cash, 2),
        ending_pending_dividends=round(end_pending_div, 2),
        ending_cash_balance=round(end_cash_balance, 2),
        final_portfolio_value=round(final_portfolio_value, 2),
        net_profit=round(net_profit, 2),
        total_roi_pct=round(total_roi_pct, 6),
        xirr=round(xirr_val, 6),
        twrr_total=round(twrr_total, 6),
        twrr_annualized=round(twrr_ann, 6),
        max_drawdown=round(mdd, 6),
        sharpe_ratio=round(sharpe, 4),
    )

    asset_summaries: List[DCAAssetSummary] = []
    for t in tickers:
        bar = last_known_bar[t]
        px = bar.close if bar is not None else 0.0
        asset_summaries.append(
            DCAAssetSummary(
                ticker=t,
                name=names_by_ticker.get(t, t),
                target_weight=config.allocation[t],
                ending_shares=round(shares_held[t], 6),
                ending_price=round(px, 4),
                ending_market_value=round(shares_held[t] * px, 2),
                external_principal_invested=round(ext_principal_by_ticker[t], 2),
                net_stock_cost=round(net_cost_by_ticker[t], 2),
                total_fees_paid=round(fees_by_ticker[t], 2),
                net_dividends_received=round(div_net_by_ticker[t], 2),
                drip_reinvested_amount=round(drip_amt_by_ticker[t], 2),
                ending_idle_cash=round(external_idle_cash[t] + dividend_cash_pool[t], 2),
            )
        )

    return DCABacktestReport(
        config=config,
        summary=summary,
        asset_summaries=asset_summaries,
        daily_curve=daily_curve,
        transactions=transactions,
        dividend_events=dividend_events,
        schedule_logs=schedule_logs,
    )


def generate_dca_markdown_report(report: DCABacktestReport) -> str:
    """Render a transparent, complete Markdown report for the DCA Buy & Hold benchmark."""
    c = report.config
    s = report.summary
    alloc_str = " / ".join(f"`{k}` {v:.0%}" for k, v in c.allocation.items())
    fee_mode_zh = "預算內扣手續費 (固定扣款額含費)" if c.fee_mode == "inclusive" else "預算外加手續費 (滿額買股再加費)"
    drip_mode_zh = "股息發放日立即再投入原標的" if c.reinvest_immediately else "併入下一次定期定額扣款日再投入"

    lines = [
        f"# 多標的定期定額（DCA）Buy & Hold 歷史基準回測報表 ({c.market})",
        "",
        "## 1. 回測配置與嚴格會計口徑",
        f"- **回測區間**：`{s.start_date}` ~ `{s.end_date}`（共 `{s.trading_days}` 交易日，`{s.dca_executions}` 次扣款）",
        f"- **資產配置**：{alloc_str}",
        f"- **定期定額規則**：每月 `{c.investment_day}` 日投入 `{c.monthly_contribution:,.0f}`｜零股交易：`{'開啟' if c.allow_fractional else '關閉 (整股，零頭滾入下期)'}`",
        f"- **手續費規則**：費率 `{c.buy_fee_rate:.4%}` × 折數 `{c.fee_discount:.2f}`（最低 `{c.min_fee:,.0f}`）｜口徑：**{fee_mode_zh}**",
        f"- **真實股息再投入 (DRIP)**：採用未還原價＋獨立股息事件｜預扣稅率 `{c.dividend_tax_rate:.1%}`｜發放延遲 `{c.effective_pay_delay}` 交易日｜模式：**{drip_mode_zh}**",
        "",
        "## 2. 核心帳務摘要與績效指標",
        "",
        "| 會計 / 績效項目 | 數值 | 說明 |",
        "| :--- | :---: | :--- |",
        f"| **累積外部投入總本金（含手續費）** | **{s.total_invested_capital:,.2f}** | 實際投入市場之外部總本金（不含未投入之閒置零頭與股息再投入） |",
        f"| 純淨股票買入成本（不含手續費） | {s.net_stock_cost:,.2f} | 外部資金實際買到股票的純淨成本 |",
        f"| 累積買入手續費（外部 / 股息再投入） | {s.total_fees_paid:,.2f} | 外部買入 `{s.total_external_fees:,.2f}` ＋ 股息再投入 `{s.total_drip_fees:,.2f}` |",
        f"| 累積獲得淨現金股息（稅前 / 稅額） | {s.total_dividends_net:,.2f} | 稅前 `{s.total_dividends_gross:,.2f}` － 預扣稅 `{s.total_dividend_tax:,.2f}`（已再投入 `{s.total_drip_reinvested:,.2f}`） |",
        f"| **最終總資產價值** | **{s.final_portfolio_value:,.2f}** | 期末持股 `{s.ending_holdings_value:,.2f}` ＋ 帳戶現金 `{s.ending_cash_balance:,.2f}` ＋ 應收未發股息 `{s.ending_pending_dividends:,.2f}` |",
        f"| **總淨損益金額** | **{s.net_profit:+,.2f}** | 已扣除未投入市場之外部閒置零頭 `{s.ending_external_idle_cash:,.2f}`，零虛增損益 |",
        f"| **總報酬率 (Total ROI %)** | **{s.total_roi_pct:+.2%}** | `總淨損益 / 累積外部投入總本金` |",
        f"| **內部報酬率 (XIRR / 資金加權年化)** | **{s.xirr:+.2%}** | 考量每筆現金流精確日期之定期定額真實年化報酬 |",
        f"| 時間加權報酬率 (TWRR 累積 / 年化) | {s.twrr_total:+.2%} / {s.twrr_annualized:+.2%} | 消除資金進出干擾，便於直接與主動策略（TSM）同維度比較 |",
        f"| 最大回撤 (MDD) | {s.max_drawdown:.2%} | 基於 TWRR 淨值曲線之真實波峰至波谷最大縮水幅度 |",
        f"| 年化夏普比率 (Sharpe Ratio) | {s.sharpe_ratio:.2f} | 基於 TWRR 日超額報酬計算 |",
        "",
        "## 3. 各標的期末持股與帳務明細",
        "",
        "| 代號 | 目標權重 | 期末股數 | 期末未還原價 | 期末市值 | 外部投入本金(含費) | 純淨股票成本 | 總手續費 | 實領淨股息 | 股息再投入 | 剩餘零頭現金 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in report.asset_summaries:
        lines.append(
            f"| `{a.ticker}` | {a.target_weight:.0%} | {a.ending_shares:,.4f} | {a.ending_price:,.2f} | "
            f"{a.ending_market_value:,.2f} | {a.external_principal_invested:,.2f} | {a.net_stock_cost:,.2f} | "
            f"{a.total_fees_paid:,.2f} | {a.net_dividends_received:,.2f} | {a.drip_reinvested_amount:,.2f} | "
            f"{a.ending_idle_cash:,.2f} |"
        )

    lines.extend(["", "---", "*本報表由事件驅動未還原價＋真實 DRIP 帳務引擎產出，僅供客觀量化基準研究參考。*"])
    return "\n".join(lines)
