"""Layer 1: Historical portfolio ledger persistence (JSON), validation, fee/tax calculator & CSV I/O.

Strictly enforces accounting guardrails from 07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC.md:
- Persists real historical transactions to `data/historical_ledger.json`.
- Auto-backfills missing historical unadjusted Close price and USDTWD=X FX rate on add/import.
- Validates chronological inventory & cash constraints (blocks negative share inventory and
  insufficient cash when `allow_margin=False`).
"""

from __future__ import annotations

import csv
import io
import json
import math
import uuid
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from config import BASE_DIR
from models.schemas import (
    CurrencyType,
    EventType,
    HistoricalLedgerEvent,
    MarketType,
    SplitMismatchAlert,
)
from services.fx_fetcher import (
    get_fx_rate_to_twd,
    lookup_historical_close_on_or_before,
    lookup_ticker_name,
)
from services.raw_dividend_fetcher import normalize_dca_ticker

DEFAULT_LEDGER_PATH = BASE_DIR / "data" / "historical_ledger.json"
PAPER_LEDGER_PATH = BASE_DIR / "data" / "paper_ledger.json"
TW_PAPER_LEDGER_PATH = BASE_DIR / "data" / "tw_paper_ledger.json"

BrokerFeeProfile = Literal["YUANTA_STANDARD", "YUANTA_DCA"]

# Same-day deterministic replay priority: inflows & splits before buys, buys before sells/withdrawals
EVENT_SORT_ORDER: Dict[EventType, int] = {
    "DEPOSIT": 0,
    "DIVIDEND": 1,
    "INCOME": 1,
    "STOCK_SPLIT": 2,
    "BUY": 3,
    "SELL": 4,
    "WITHDRAW": 5,
}

CSV_COLUMNS: List[str] = [
    "event_id",
    "date",
    "event_type",
    "ticker",
    "name",
    "market",
    "shares",
    "price",
    "cash_amount",
    "fee",
    "tax",
    "currency",
    "fx_rate_to_twd",
    "note",
    "strategy_tag",
]

DEFAULT_STRATEGY_TAGS: List[str] = [
    "未分類",
    "核心被動 DCA",
    "主動下鞅策略",
    "既有長期部位",
]


class LedgerValidationError(ValueError):
    """Raised when historical ledger events violate accounting constraints (e.g., negative inventory)."""


def is_tw_etf_ticker(ticker: str) -> bool:
    """Heuristic for Taiwan ETF codes (e.g., 0050.TW, 0056.TW, 00878.TW, 00937B.TWO)."""
    cleaned = ticker.strip().upper().split(".")[0]
    return cleaned.startswith("00")


def calculate_default_fee_and_tax(
    event_type: EventType,
    market: Optional[MarketType],
    ticker: Optional[str],
    shares: float,
    price: float,
    cash_amount: float = 0.0,
    tw_fee_discount: float = 0.6,
    us_dividend_withholding_rate: float = 0.0,
    fee_profile: BrokerFeeProfile = "YUANTA_STANDARD",
) -> Tuple[float, float]:
    """Compute default Yuanta Securities (元大證券) commission fee and tax in local currency.

    Yuanta Securities (元大證券) default rules:
    - TW (`YUANTA_STANDARD` 電子下單):
      * BUY / SELL fee: 0.1425% * discount (default 6折 = 0.6), floored to integer TWD;
        min NT$1 for odd lots (< 1,000 shares), min NT$20 for board lots (>= 1,000 shares).
      * SELL tax: 0.10% for TW ETFs (`00xxx`), 0.30% for regular TW stocks.
    - TW (`YUANTA_DCA` 定期定額):
      * BUY fee: flat NT$1; SELL follows `YUANTA_STANDARD`.
    - US (`YUANTA_STANDARD` 投資先生複委託電子單):
      * BUY / SELL fee: 0.1% (0.001) of notional, min US$1.00 (rounded to 2 decimals).
    - US (`YUANTA_DCA` 美股定期定額 / 日日扣):
      * BUY fee: 0.1% (0.001) of notional, capped at US$1.00 (min US$0.01);
        SELL follows `YUANTA_STANDARD` (0.1%, min US$1.00).
    - DIVIDEND (TW & US): default 0 fee & 0 tax, since users enter actual net cash credited
      after brokerage/withholding deductions (manual fee/tax still supported if entered).
    """
    if event_type in ("DEPOSIT", "WITHDRAW", "INCOME", "STOCK_SPLIT"):
        return 0.0, 0.0

    notional = max(0.0, shares * price)
    if market == "TW":
        if event_type == "BUY":
            if notional <= 0.0:
                return 0.0, 0.0
            if fee_profile == "YUANTA_DCA":
                return 1.0, 0.0
            raw_fee = notional * 0.001425 * tw_fee_discount
            min_fee = 20.0 if shares >= 1000.0 else 1.0
            fee = float(math.floor(max(min_fee, raw_fee)))
            return fee, 0.0
        if event_type == "SELL":
            if notional <= 0.0:
                return 0.0, 0.0
            raw_fee = notional * 0.001425 * tw_fee_discount
            min_fee = 20.0 if shares >= 1000.0 else 1.0
            fee = float(math.floor(max(min_fee, raw_fee)))
            tax_rate = 0.001 if (ticker and is_tw_etf_ticker(ticker)) else 0.003
            tax = float(math.floor(notional * tax_rate))
            return fee, tax
        if event_type == "DIVIDEND":
            return 0.0, 0.0

    if market == "US":
        if event_type == "BUY":
            if notional <= 0.0:
                return 0.0, 0.0
            raw_fee = notional * 0.001
            if fee_profile == "YUANTA_DCA":
                fee = round(min(1.0, max(0.01, raw_fee)), 2)
            else:
                fee = round(max(1.0, raw_fee), 2)
            return fee, 0.0
        if event_type == "SELL":
            if notional <= 0.0:
                return 0.0, 0.0
            fee = round(max(1.0, notional * 0.001), 2)
            return fee, 0.0
        if event_type == "DIVIDEND":
            gross = cash_amount if cash_amount > 0.0 else notional
            tax = round(gross * us_dividend_withholding_rate, 4) if gross > 0.0 else 0.0
            return 0.0, tax

    return 0.0, 0.0


def sort_ledger_events(events: Sequence[HistoricalLedgerEvent]) -> List[HistoricalLedgerEvent]:
    """Sort ledger events deterministically by (date, same-day accounting priority, original index)."""
    indexed = list(enumerate(events))
    indexed.sort(key=lambda pair: (pair[1].date, EVENT_SORT_ORDER.get(pair[1].event_type, 99), pair[0]))
    return [ev for _, ev in indexed]


def validate_ledger_events(
    events: Sequence[HistoricalLedgerEvent],
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Validate chronological accounting integrity of historical ledger events.

    Checks:
    1. Every event date is valid ISO `YYYY-MM-DD`.
    2. Ticker/shares/price/cash_amount fields match event type semantics.
    3. No negative share inventory on SELL (`shares_to_sell <= current_shares`).
    4. No negative cash balance after BUY/WITHDRAW unless `allow_margin=True`.

    Returns the chronologically sorted list of validated events.
    """
    if not events:
        return []

    for ev in events:
        try:
            date.fromisoformat(ev.date)
        except ValueError as exc:
            raise LedgerValidationError(
                f"事件 {ev.event_id} 日期格式錯誤：`{ev.date}`（必須為 YYYY-MM-DD）。"
            ) from exc

        if ev.event_type in ("BUY", "SELL"):
            if not ev.ticker or not ev.ticker.strip():
                raise LedgerValidationError(f"[{ev.date}] {ev.event_type} 事件必須指定標的代號 (ticker)。")
            if ev.shares <= 0.0:
                raise LedgerValidationError(f"[{ev.date}] {ev.ticker} {ev.event_type} 股數必須大於 0。")
            if ev.price <= 0.0:
                raise LedgerValidationError(
                    f"[{ev.date}] {ev.ticker} {ev.event_type} 成交單價必須大於 0（或啟用歷史收盤價自動回填）。"
                )
        elif ev.event_type in ("DEPOSIT", "WITHDRAW", "INCOME"):
            if ev.cash_amount <= 0.0:
                raise LedgerValidationError(f"[{ev.date}] {ev.event_type} 現金金額必須大於 0。")
        elif ev.event_type == "DIVIDEND":
            if not ev.ticker or not ev.ticker.strip():
                raise LedgerValidationError(f"[{ev.date}] DIVIDEND 事件必須指定標的代號 (ticker)。")
            gross = ev.cash_amount if ev.cash_amount > 0.0 else ev.shares * ev.price
            if gross <= 0.0:
                raise LedgerValidationError(f"[{ev.date}] {ev.ticker} DIVIDEND 現金股息金額必須大於 0。")
        elif ev.event_type == "STOCK_SPLIT":
            if not ev.ticker or not ev.ticker.strip():
                raise LedgerValidationError(f"[{ev.date}] STOCK_SPLIT 事件必須指定標的代號 (ticker)。")
            if ev.shares <= 0.0:
                raise LedgerValidationError(
                    f"[{ev.date}] {ev.ticker} STOCK_SPLIT 拆股比例或配股數必須大於 0。"
                )

    sorted_events = sort_ledger_events(events)
    holdings: Dict[str, float] = {}
    cash_twd = 0.0
    eps_shares = 1e-4  # 0.0001-share tolerance matching UI 4-decimal display rounding
    eps_cash = 1e-2  # 0.01 TWD rounding tolerance

    for ev in sorted_events:
        fx = float(ev.fx_rate_to_twd)
        ticker_key = ev.ticker.strip().upper() if ev.ticker else ""

        if ev.event_type == "DEPOSIT":
            cash_twd += ev.cash_amount * fx
        elif ev.event_type == "WITHDRAW":
            outflow = ev.cash_amount * fx
            if not allow_margin and cash_twd - outflow < -eps_cash:
                raise LedgerValidationError(
                    f"[{ev.date}] 提領金額 NT${outflow:,.2f} 超過當下現金餘額 NT${cash_twd:,.2f}，"
                    "請檢查歷史出入金順序或勾選允許融資。"
                )
            cash_twd -= outflow
        elif ev.event_type == "BUY":
            outflow = (ev.shares * ev.price + ev.fee + ev.tax) * fx
            if not allow_margin and cash_twd - outflow < -eps_cash:
                raise LedgerValidationError(
                    f"[{ev.date}] 買入 {ticker_key} 所需資金 NT${outflow:,.2f} 超過當下現金餘額 NT${cash_twd:,.2f}，"
                    "請先登錄對應的 DEPOSIT 入金紀錄或勾選允許融資。"
                )
            cash_twd -= outflow
            holdings[ticker_key] = holdings.get(ticker_key, 0.0) + ev.shares
        elif ev.event_type == "SELL":
            held = holdings.get(ticker_key, 0.0)
            if ev.shares > held + eps_shares:
                raise LedgerValidationError(
                    f"[{ev.date}] 帳務檢核失敗（負庫存攔截）：欲賣出 {ticker_key} {ev.shares:,.6g} 股，"
                    f"但當下實際持有股數僅 {held:,.6g} 股。"
                )
            remaining = max(0.0, held - ev.shares)
            holdings[ticker_key] = 0.0 if remaining <= eps_shares else remaining
            proceeds = (ev.shares * ev.price - ev.fee - ev.tax) * fx
            cash_twd += proceeds
        elif ev.event_type == "DIVIDEND":
            gross_local = ev.cash_amount if ev.cash_amount > 0.0 else ev.shares * ev.price
            net_div_twd = (gross_local - ev.fee - ev.tax) * fx
            cash_twd += net_div_twd
        elif ev.event_type == "INCOME":
            net_inc_twd = (ev.cash_amount - ev.fee - ev.tax) * fx
            cash_twd += net_inc_twd
        elif ev.event_type == "STOCK_SPLIT":
            held = holdings.get(ticker_key, 0.0)
            if held <= eps_shares:
                raise LedgerValidationError(
                    f"[{ev.date}] {ticker_key} 發生 STOCK_SPLIT，但當下持有股數為 0。"
                )
            # Interpret shares > 0 as split multiplier if price == 0 (e.g., 2.0 for 2-for-1 split)
            holdings[ticker_key] = held * ev.shares

    return sorted_events


def enrich_event_market_data(
    event: HistoricalLedgerEvent,
    auto_fill_price: bool = True,
    auto_fill_fx: bool = True,
    auto_fill_fees: bool = False,
    auto_fill_name: Optional[bool] = None,
    tw_fee_discount: float = 0.6,
    fee_profile: BrokerFeeProfile = "YUANTA_STANDARD",
    round_shares_to_int: bool = False,
    cash_amount_is_twd: bool = False,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> HistoricalLedgerEvent:
    """Normalize ticker and auto-backfill missing historical unadjusted Close price / FX / name / shares / fees.

    Supports amount-based entry: for `BUY` or `SELL`, if `shares <= 0` and `cash_amount > 0`,
    automatically derives `shares` using the resolved historical unadjusted `Close` price.
    For US stocks, if `cash_amount_is_twd=True` (or `currency == "TWD"` on a US stock event),
    automatically converts the entered TWD amount into USD using the historical `USDTWD=X` rate.
    """
    data = event.model_dump()
    user_note = (data.get("note") or "").strip()
    calc_details: List[str] = []
    should_fill_name = auto_fill_price if auto_fill_name is None else auto_fill_name

    market: Optional[MarketType] = data.get("market")
    ticker_raw: Optional[str] = data.get("ticker")
    if ticker_raw:
        cleaned_t = ticker_raw.strip().upper()
        if market is None:
            market = "TW" if (cleaned_t.endswith(".TW") or cleaned_t.endswith(".TWO") or cleaned_t.isdigit()) else "US"
            data["market"] = market
        data["ticker"] = normalize_dca_ticker(cleaned_t, market)
        if should_fill_name and not (data.get("name") or "").strip():
            data["name"] = lookup_ticker_name(data["ticker"], market)

    # For US stocks: if user entered TWD (either via `cash_amount_is_twd=True` or `currency == "TWD"`),
    # switch event currency to USD and convert cash_amount from TWD -> USD at historical USDTWD=X.
    converted_twd_amount: Optional[float] = None
    is_us_twd_input = (
        market == "US"
        and data["event_type"] in ("BUY", "SELL", "DIVIDEND")
        and (cash_amount_is_twd or data.get("currency") == "TWD")
    )
    if is_us_twd_input:
        data["currency"] = "USD"

    currency: CurrencyType = data.get("currency", "TWD")
    if currency == "TWD":
        data["fx_rate_to_twd"] = 1.0
    elif auto_fill_fx and (data.get("fx_rate_to_twd") is None or float(data["fx_rate_to_twd"]) <= 0.0 or float(data["fx_rate_to_twd"]) == 1.0):
        data["fx_rate_to_twd"] = get_fx_rate_to_twd(
            currency="USD",
            target_date=data["date"],
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    if is_us_twd_input and float(data.get("cash_amount", 0.0)) > 0.0:
        fx_for_conv = float(data["fx_rate_to_twd"])
        if fx_for_conv > 0.0:
            converted_twd_amount = float(data["cash_amount"])
            data["cash_amount"] = round(converted_twd_amount / fx_for_conv, 4)

    # Case A: BUY / SELL with known `shares > 0` and known total `cash_amount > 0`, but `price <= 0`
    # -> Back-calculate exact execution price & fee/tax directly from total cash_amount (inclusive of fee/tax)
    #    instead of overwriting with historical Close!
    ev_type: EventType = data["event_type"]
    # For DIVIDEND with explicit cash_amount, ignore manually entered shares (reconciled chronologically from holdings)
    if ev_type == "DIVIDEND" and float(data.get("cash_amount", 0.0)) > 0.0:
        data["shares"] = 0.0
    price_val = float(data.get("price", 0.0))
    shares_val = float(data.get("shares", 0.0))
    cash_val = float(data.get("cash_amount", 0.0))
    fee_val = float(data.get("fee", 0.0))
    tax_val = float(data.get("tax", 0.0))

    price_derived_from_amount = False
    if ev_type in ("BUY", "SELL") and shares_val > 0.0 and cash_val > 0.0 and price_val > 0.0:
        implied_notional = shares_val * price_val
        if abs(implied_notional - cash_val) / max(cash_val, 1.0) > 0.05:
            raise LedgerValidationError(
                f"[{data['date']}] {data.get('ticker') or ''} 同時填寫了成交單價 ({price_val:,.4f}) 與現金金額 ({cash_val:,.2f})，"
                f"但股數×單價 ({implied_notional:,.2f}) 與金額落差過大！若要由金額反推單價，請將成交單價設為 0。"
            )
        data["cash_amount"] = 0.0

    if ev_type in ("BUY", "SELL") and shares_val > 0.0 and cash_val > 0.0 and price_val <= 0.0:
        mkt = data.get("market")
        tkr = data.get("ticker")
        if ev_type == "BUY":
            if auto_fill_fees and fee_val == 0.0 and tax_val == 0.0:
                if mkt == "TW":
                    eff_rate = 0.0 if fee_profile == "YUANTA_DCA" else (0.001425 * tw_fee_discount)
                    est_notional = cash_val / (1.0 + eff_rate)
                    fee_val, tax_val = calculate_default_fee_and_tax(
                        event_type="BUY",
                        market="TW",
                        ticker=tkr,
                        shares=shares_val,
                        price=est_notional / shares_val,
                        tw_fee_discount=tw_fee_discount,
                        fee_profile=fee_profile,
                    )
                elif mkt == "US":
                    est_notional = cash_val / 1.001
                    fee_val, tax_val = calculate_default_fee_and_tax(
                        event_type="BUY",
                        market="US",
                        ticker=tkr,
                        shares=shares_val,
                        price=est_notional / shares_val,
                        fee_profile=fee_profile,
                    )
            net_stock_cost = cash_val - fee_val - tax_val
            if net_stock_cost <= 0.0:
                raise LedgerValidationError(
                    f"[{data['date']}] 含費總投入金額 {cash_val:,.2f} 不足以支付手續費與稅負 {fee_val + tax_val:,.2f}。"
                )
            price_val = round(net_stock_cost / shares_val, 6)
        else:
            # SELL: cash_val represents net proceeds received (shares * price - fee - tax = cash_val)
            if auto_fill_fees and fee_val == 0.0 and tax_val == 0.0:
                if mkt == "TW":
                    eff_fee_rate = 0.001425 * tw_fee_discount
                    eff_tax_rate = 0.001 if (tkr and is_tw_etf_ticker(tkr)) else 0.003
                    est_gross = cash_val / (1.0 - eff_fee_rate - eff_tax_rate)
                    fee_val, tax_val = calculate_default_fee_and_tax(
                        event_type="SELL",
                        market="TW",
                        ticker=tkr,
                        shares=shares_val,
                        price=est_gross / shares_val,
                        tw_fee_discount=tw_fee_discount,
                        fee_profile=fee_profile,
                    )
                elif mkt == "US":
                    est_gross = cash_val / (1.0 - 0.001)
                    fee_val, tax_val = calculate_default_fee_and_tax(
                        event_type="SELL",
                        market="US",
                        ticker=tkr,
                        shares=shares_val,
                        price=est_gross / shares_val,
                        fee_profile=fee_profile,
                    )
            gross_proceeds = cash_val + fee_val + tax_val
            price_val = round(gross_proceeds / shares_val, 6)

        data["price"] = price_val
        data["fee"] = fee_val
        data["tax"] = tax_val
        data["cash_amount"] = 0.0
        price_derived_from_amount = True
        calc_details.append(
            f"推算單價 {price_val:,.4f}，手續費 {fee_val:,.2f}、稅 {tax_val:,.2f}"
        )

    if (
        not price_derived_from_amount
        and auto_fill_price
        and data["event_type"] in ("BUY", "SELL")
        and float(data.get("price", 0.0)) <= 0.0
    ):
        if data.get("ticker") and data.get("market"):
            resolved_t, hist_close = lookup_historical_close_on_or_before(
                ticker=data["ticker"],
                market=data["market"],
                target_date=data["date"],
                use_cache=use_cache,
                cache_dir=cache_dir,
            )
            data["ticker"] = resolved_t
            if hist_close is not None and hist_close > 0.0:
                data["price"] = round(float(hist_close), 4)

    # Case B: BUY / SELL with `shares <= 0` and `cash_amount > 0` -> derive shares from amount & price
    price_val = float(data.get("price", 0.0))
    shares_val = float(data.get("shares", 0.0))
    cash_val = float(data.get("cash_amount", 0.0))
    fee_val = float(data.get("fee", 0.0))
    tax_val = float(data.get("tax", 0.0))

    if ev_type in ("BUY", "SELL") and shares_val <= 0.0 and cash_val > 0.0:
        if price_val <= 0.0:
            raise LedgerValidationError(
                f"[{data['date']}] 無法依金額推算 {data.get('ticker') or ''} 股數：找不到有效的歷史收盤價或成交單價。"
            )
        if ev_type == "BUY":
            if auto_fill_fees and fee_val == 0.0 and tax_val == 0.0:
                if data.get("market") == "TW":
                    eff_rate = 0.0 if fee_profile == "YUANTA_DCA" else (0.001425 * tw_fee_discount)
                    est_shares = (cash_val / (1.0 + eff_rate)) / price_val
                    est_fee, _ = calculate_default_fee_and_tax(
                        event_type="BUY",
                        market="TW",
                        ticker=data.get("ticker"),
                        shares=est_shares,
                        price=price_val,
                        tw_fee_discount=tw_fee_discount,
                        fee_profile=fee_profile,
                    )
                    net_budget = max(0.0, cash_val - est_fee)
                elif data.get("market") == "US":
                    est_shares = (cash_val / 1.001) / price_val
                    est_fee, _ = calculate_default_fee_and_tax(
                        event_type="BUY",
                        market="US",
                        ticker=data.get("ticker"),
                        shares=est_shares,
                        price=price_val,
                        fee_profile=fee_profile,
                    )
                    net_budget = max(0.0, cash_val - est_fee)
                else:
                    net_budget = cash_val
                derived_shares = net_budget / price_val
            else:
                net_budget = max(0.0, cash_val - fee_val - tax_val)
                derived_shares = net_budget / price_val
        else:
            # SELL: cash_val is net proceeds received in pocket (shares * price - fee - tax == cash_val)
            if auto_fill_fees and fee_val == 0.0 and tax_val == 0.0:
                if data.get("market") == "TW":
                    eff_fee_rate = 0.001425 * tw_fee_discount
                    eff_tax_rate = 0.001 if (data.get("ticker") and is_tw_etf_ticker(data["ticker"])) else 0.003
                    est_gross = cash_val / (1.0 - eff_fee_rate - eff_tax_rate)
                    est_fee, est_tax = calculate_default_fee_and_tax(
                        event_type="SELL",
                        market="TW",
                        ticker=data.get("ticker"),
                        shares=est_gross / price_val,
                        price=price_val,
                        tw_fee_discount=tw_fee_discount,
                        fee_profile=fee_profile,
                    )
                    gross_needed = cash_val + est_fee + est_tax
                elif data.get("market") == "US":
                    est_gross = cash_val / (1.0 - 0.001)
                    est_fee, est_tax = calculate_default_fee_and_tax(
                        event_type="SELL",
                        market="US",
                        ticker=data.get("ticker"),
                        shares=est_gross / price_val,
                        price=price_val,
                        fee_profile=fee_profile,
                    )
                    gross_needed = cash_val + est_fee + est_tax
                else:
                    gross_needed = cash_val
                derived_shares = gross_needed / price_val
            else:
                derived_shares = (cash_val + fee_val + tax_val) / price_val

        if round_shares_to_int and data.get("market") == "TW":
            derived_shares = float(math.floor(derived_shares))
        else:
            derived_shares = round(derived_shares, 6)

        if derived_shares <= 0.0:
            raise LedgerValidationError(
                f"[{data['date']}] 投入/賣出金額 {cash_val:,.2f} 不足以在價格 {price_val:,.2f} 成交至少 1 股。"
            )

        data["shares"] = derived_shares
        data["cash_amount"] = 0.0
        calc_details.append(f"依價格 {price_val:,.2f} 推算 {derived_shares:g} 股")

    # For US DIVIDEND with auto_fill_fees=True and manual fee/tax == 0:
    # Treat user-entered cash_amount as NET received after 30% US withholding tax,
    # and back-calculate gross cash_amount & 30% withholding tax so (cash_amount - tax) == net received!
    dividend_tax_back_calculated = False
    if (
        ev_type == "DIVIDEND"
        and data.get("market") == "US"
        and auto_fill_fees
        and float(data.get("fee", 0.0)) == 0.0
        and float(data.get("tax", 0.0)) == 0.0
        and float(data.get("cash_amount", 0.0)) > 0.0
    ):
        net_div_local = float(data["cash_amount"])
        gross_div_local = round(net_div_local / 0.70, 2)
        tax_div_local = round(gross_div_local - net_div_local, 2)
        data["cash_amount"] = gross_div_local
        data["tax"] = tax_div_local
        data["fee"] = 0.0
        dividend_tax_back_calculated = True

    if (
        not price_derived_from_amount
        and not dividend_tax_back_calculated
        and auto_fill_fees
        and float(data.get("fee", 0.0)) == 0.0
        and float(data.get("tax", 0.0)) == 0.0
    ):
        calc_fee, calc_tax = calculate_default_fee_and_tax(
            event_type=data["event_type"],
            market=data.get("market"),
            ticker=data.get("ticker"),
            shares=float(data.get("shares", 0.0)),
            price=float(data.get("price", 0.0)),
            cash_amount=float(data.get("cash_amount", 0.0)),
            tw_fee_discount=tw_fee_discount,
            fee_profile=fee_profile,
        )
        data["fee"] = calc_fee
        data["tax"] = calc_tax

    # Assemble clean, informative stock-specific note (always showing TWD invested amount for BUY)
    if data.get("ticker"):
        stock_label = _format_stock_label(data.get("ticker"), data.get("name"))
        fx_final = float(data.get("fx_rate_to_twd", 1.0))
        final_shares = float(data.get("shares", 0.0))
        final_price = float(data.get("price", 0.0))
        final_fee = float(data.get("fee", 0.0))
        final_tax = float(data.get("tax", 0.0))

        if ev_type == "BUY":
            total_local = final_shares * final_price + final_fee + final_tax
            total_twd = converted_twd_amount if converted_twd_amount is not None else (total_local * fx_final)
            if data.get("currency") == "USD":
                core = f"買入 {stock_label}，投入 NT${total_twd:,.0f}（US${total_local:,.2f}，匯率 {fx_final:.4f}）"
            else:
                core = f"買入 {stock_label}，投入 NT${total_twd:,.0f}"
            if calc_details:
                core = f"{core}（{'；'.join(calc_details)}）"
            data["note"] = f"{user_note}｜{core}" if user_note else core
        elif ev_type == "SELL":
            if not user_note or calc_details:
                net_local = max(0.0, final_shares * final_price - final_fee - final_tax)
                net_twd = net_local * fx_final
                if data.get("currency") == "USD":
                    core = f"賣出 {stock_label}，實拿 NT${net_twd:,.0f}（US${net_local:,.2f}，匯率 {fx_final:.4f}）"
                else:
                    core = f"賣出 {stock_label}，實拿 NT${net_twd:,.0f}"
                if calc_details:
                    core = f"{core}（{'；'.join(calc_details)}）"
                data["note"] = f"{user_note}｜{core}" if user_note else core
        elif ev_type == "DIVIDEND":
            gross_local = float(data.get("cash_amount", 0.0))
            if gross_local <= 0.0:
                gross_local = final_shares * final_price
            net_local = max(0.0, gross_local - final_fee - final_tax)
            if converted_twd_amount is not None and (dividend_tax_back_calculated or (final_fee == 0.0 and final_tax == 0.0)):
                net_twd = converted_twd_amount
            else:
                net_twd = net_local * fx_final
            if data.get("currency") == "USD":
                if final_tax > 0.0:
                    core = (
                        f"{stock_label} 現金股息入帳，實領 NT${net_twd:,.0f}"
                        f"（稅後 US${net_local:,.2f}，稅前 US${gross_local:,.2f}，"
                        f"反推預扣稅 30% US${final_tax:,.2f}，匯率 {fx_final:.4f}）"
                    )
                else:
                    core = (
                        f"{stock_label} 現金股息入帳，實領 NT${net_twd:,.0f}"
                        f"（US${net_local:,.2f}，匯率 {fx_final:.4f}）"
                    )
            else:
                core = f"{stock_label} 現金股息入帳，實領 NT${net_twd:,.0f}"
            data["note"] = f"{user_note}｜{core}" if user_note else core
        elif ev_type == "STOCK_SPLIT" and not user_note:
            data["note"] = f"{stock_label} 拆股／配股調整"
    elif ev_type == "INCOME" and not user_note:
        fx_final = float(data.get("fx_rate_to_twd", 1.0))
        net_local = max(0.0, float(data.get("cash_amount", 0.0)) - float(data.get("fee", 0.0)) - float(data.get("tax", 0.0)))
        net_twd = net_local * fx_final
        data["note"] = f"退稅／利息／其他收益入帳，實領 NT${net_twd:,.0f}"

    return HistoricalLedgerEvent.model_validate(data)


def load_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> List[HistoricalLedgerEvent]:
    """Load persisted historical ledger events from JSON file (returns empty list if missing)."""
    if not ledger_path.exists():
        return []
    raw_text = ledger_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    payload = json.loads(raw_text)
    if not isinstance(payload, list):
        raise LedgerValidationError(f"帳本檔案格式異常（預期 JSON list）：{ledger_path}")
    events = [HistoricalLedgerEvent.model_validate(item) for item in payload]
    return sort_ledger_events(events)


def save_ledger(
    events: Sequence[HistoricalLedgerEvent],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    validate: bool = True,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Validate (optional) and persist historical ledger events to JSON (+ auto-sync to GitHub when configured)."""
    final_events = validate_ledger_events(events, allow_margin=allow_margin) if validate else sort_ledger_events(events)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [ev.model_dump() for ev in final_events]
    content_text = json.dumps(serialized, ensure_ascii=False, indent=2)
    ledger_path.write_text(content_text, encoding="utf-8")

    # Auto-sync to private GitHub repo ONLY when writing the production real or paper ledger paths
    try:
        resolved_path = ledger_path.resolve()
        if resolved_path == DEFAULT_LEDGER_PATH.resolve():
            from services.watchlist_sync import sync_repo_file_to_github

            sync_repo_file_to_github(
                rel_path="data/historical_ledger.json",
                content_text=content_text,
                commit_message=f"chore(ledger): sync historical ledger ({len(final_events)} events)",
            )
        elif resolved_path == PAPER_LEDGER_PATH.resolve():
            from services.watchlist_sync import sync_repo_file_to_github

            sync_repo_file_to_github(
                rel_path="data/paper_ledger.json",
                content_text=content_text,
                commit_message=f"chore(paper-ledger): sync paper trading ledger ({len(final_events)} events)",
            )
        elif resolved_path == TW_PAPER_LEDGER_PATH.resolve():
            from services.watchlist_sync import sync_repo_file_to_github

            sync_repo_file_to_github(
                rel_path="data/tw_paper_ledger.json",
                content_text=content_text,
                commit_message=f"chore(tw-paper-ledger): sync TW paper trading ledger ({len(final_events)} events)",
            )
    except Exception:
        pass
    return final_events


def _format_stock_label(ticker: Optional[str], name: Optional[str]) -> str:
    """Format human-readable stock label such as '2357.TW (華碩)' or 'VOO'."""
    t = (ticker or "").strip()
    n = (name or "").strip()
    if t and n and n != t:
        return f"{t} ({n})"
    return t or n or "未知標的"


def _build_matching_deposit_for_buy(
    buy_event: HistoricalLedgerEvent,
    original_cash_amount: float = 0.0,
) -> HistoricalLedgerEvent:
    """Create a matching same-day DEPOSIT event covering a BUY event's local outflow.

    When the user specified an original `cash_amount` budget (e.g., 880,000 TWD) and
    integer-share rounding left a small unspent cash remainder (e.g., 81 TWD), preserves
    the full `original_cash_amount` as the DEPOSIT so the remainder stays in cash balance.
    """
    outflow_local = round(buy_event.shares * buy_event.price + buy_event.fee + buy_event.tax, 4)
    deposit_amount = round(max(outflow_local, float(original_cash_amount)), 4)
    stock_label = _format_stock_label(buy_event.ticker, buy_event.name)
    return HistoricalLedgerEvent(
        event_id=f"dep-{buy_event.event_id}",
        date=buy_event.date,
        event_type="DEPOSIT",
        ticker=None,
        market=None,
        shares=0.0,
        price=0.0,
        cash_amount=deposit_amount,
        fee=0.0,
        tax=0.0,
        currency=buy_event.currency,
        fx_rate_to_twd=buy_event.fx_rate_to_twd,
        note=f"自動對應買進 {stock_label} 外部入金",
        strategy_tag=buy_event.strategy_tag,
    )


def _is_auto_deposit_event(ev: HistoricalLedgerEvent) -> bool:
    """Return True if an event is a system-managed dynamic auto-deposit."""
    return ev.event_type == "DEPOSIT" and (
        ev.event_id.startswith("dep-ev-")
        or ev.event_id.startswith("auto-dep-")
        or (ev.note or "").startswith("自動對應買進")
        or (ev.note or "").startswith("自動補足買進")
    )


def reconcile_dividend_shares(
    events: Sequence[HistoricalLedgerEvent],
) -> List[HistoricalLedgerEvent]:
    """Chronologically replay holdings and populate each DIVIDEND event's `shares` with held shares at that date."""
    if not events:
        return []
    sorted_evs = sort_ledger_events(events)
    holdings: Dict[str, float] = {}
    updated: List[HistoricalLedgerEvent] = []
    eps_shares = 1e-4

    for ev in sorted_evs:
        t_key = ev.ticker.strip().upper() if ev.ticker else ""
        if ev.event_type == "BUY" and t_key:
            holdings[t_key] = holdings.get(t_key, 0.0) + ev.shares
            updated.append(ev)
        elif ev.event_type == "SELL" and t_key:
            rem = max(0.0, holdings.get(t_key, 0.0) - ev.shares)
            holdings[t_key] = 0.0 if rem <= eps_shares else rem
            updated.append(ev)
        elif ev.event_type == "STOCK_SPLIT" and t_key:
            if holdings.get(t_key, 0.0) > eps_shares:
                holdings[t_key] = holdings[t_key] * ev.shares
            updated.append(ev)
        elif ev.event_type == "DIVIDEND" and t_key and ev.cash_amount > 0.0:
            held_now = round(holdings.get(t_key, 0.0), 6)
            updated.append(ev.model_copy(update={"shares": held_now}))
        else:
            updated.append(ev)

    return updated


def reconcile_auto_deposits(
    events: Sequence[HistoricalLedgerEvent],
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Chronologically replay all non-auto-deposit events, sync DIVIDEND held shares, and dynamically generate shortfall DEPOSITs.

    Because users may record historical trades out of chronological order (e.g., adding an earlier
    SELL or DIVIDEND later), this strips all previous system-generated auto-deposits, replays
    events in strict chronological order, populates DIVIDEND `shares` from cumulative held shares,
    uses available cash from prior SELL / DIVIDEND / manual DEPOSIT events first, and creates an
    auto-deposit ONLY when a BUY exceeds current cash balance.
    """
    base_events = [ev for ev in events if not _is_auto_deposit_event(ev)]
    if not base_events:
        return []

    sorted_base = reconcile_dividend_shares(base_events)
    rebuilt: List[HistoricalLedgerEvent] = []
    cash_twd = 0.0
    eps_cash = 1e-2

    for ev in sorted_base:
        fx = float(ev.fx_rate_to_twd)
        if ev.event_type == "DEPOSIT":
            cash_twd += ev.cash_amount * fx
            rebuilt.append(ev)
        elif ev.event_type == "WITHDRAW":
            cash_twd -= ev.cash_amount * fx
            rebuilt.append(ev)
        elif ev.event_type == "DIVIDEND":
            gross_local = ev.cash_amount if ev.cash_amount > 0.0 else ev.shares * ev.price
            cash_twd += (gross_local - ev.fee - ev.tax) * fx
            rebuilt.append(ev)
        elif ev.event_type == "INCOME":
            cash_twd += (ev.cash_amount - ev.fee - ev.tax) * fx
            rebuilt.append(ev)
        elif ev.event_type == "SELL":
            proceeds_twd = (ev.shares * ev.price - ev.fee - ev.tax) * fx
            cash_twd += proceeds_twd
            rebuilt.append(ev)
        elif ev.event_type == "BUY":
            outflow_twd = (ev.shares * ev.price + ev.fee + ev.tax) * fx
            if cash_twd < outflow_twd - eps_cash:
                shortfall_twd = outflow_twd - cash_twd
                prior_cash = max(0.0, cash_twd)
                stock_label = _format_stock_label(ev.ticker, ev.name)
                if ev.currency == "USD" and fx > 0.0:
                    shortfall_local = round(shortfall_twd / fx, 4)
                else:
                    shortfall_local = round(shortfall_twd, 2)

                if prior_cash > 1.0:
                    dep_note = f"自動補足買進 {stock_label} 不足資金（已先抵扣帳面餘額 NT${prior_cash:,.0f}）"
                else:
                    dep_note = f"自動對應買進 {stock_label} 外部入金"

                rebuilt.append(
                    HistoricalLedgerEvent(
                        event_id=f"auto-dep-{ev.event_id}",
                        date=ev.date,
                        event_type="DEPOSIT",
                        ticker=None,
                        name=None,
                        market=None,
                        shares=0.0,
                        price=0.0,
                        cash_amount=shortfall_local,
                        fee=0.0,
                        tax=0.0,
                        currency=ev.currency,
                        fx_rate_to_twd=fx,
                        note=dep_note,
                        strategy_tag=ev.strategy_tag,
                    )
                )
                cash_twd += shortfall_local * fx
            cash_twd -= outflow_twd
            rebuilt.append(ev)
        else:
            rebuilt.append(ev)

    return validate_ledger_events(rebuilt, allow_margin=allow_margin)


def reconcile_and_save_auto_deposits(
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Recompute all dynamic auto-deposits chronologically and persist to JSON."""
    existing = load_ledger(ledger_path=ledger_path)
    reconciled = reconcile_auto_deposits(existing, allow_margin=allow_margin)
    return save_ledger(reconciled, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def apply_split_alignment(
    alerts: Sequence[SplitMismatchAlert],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Align pre-split BUY/SELL ledger records to post-split shares & price (total cost unchanged).

    Also re-syncs DIVIDEND held shares and dynamic auto-deposits chronologically.
    """
    if not alerts:
        return load_ledger(ledger_path=ledger_path)

    alert_map = {a.event_id: a for a in alerts}
    existing = load_ledger(ledger_path=ledger_path)
    had_auto_deps = any(_is_auto_deposit_event(ev) for ev in existing)

    aligned: List[HistoricalLedgerEvent] = []
    for ev in existing:
        alert = alert_map.get(ev.event_id)
        if alert is not None:
            tag = f"已依拆併股比例 {alert.detected_split_ratio:g}x 對齊口徑"
            new_note = f"{ev.note}（{tag}）" if ev.note else tag
            aligned.append(
                ev.model_copy(
                    update={
                        "shares": alert.suggested_shares,
                        "price": alert.suggested_price,
                        "note": new_note,
                    }
                )
            )
        else:
            aligned.append(ev)

    if had_auto_deps:
        aligned = reconcile_auto_deposits(aligned, allow_margin=allow_margin)
    else:
        aligned = reconcile_dividend_shares(aligned)
    return save_ledger(aligned, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def add_ledger_event(
    event: HistoricalLedgerEvent,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
    auto_fill_price: bool = True,
    auto_fill_fx: bool = True,
    auto_fill_fees: bool = True,
    fee_profile: BrokerFeeProfile = "YUANTA_STANDARD",
    round_shares_to_int: bool = False,
    auto_deposit_for_buy: bool = False,
    cash_amount_is_twd: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Enrich, validate with existing ledger, and append a new historical event.

    When `auto_deposit_for_buy=True` (or when existing ledger already uses dynamic auto-deposits),
    dynamically reconciles all auto-deposits chronologically so prior SELL / DIVIDEND proceeds
    are spent first and only true cash shortfalls trigger external DEPOSIT events.
    """
    enriched = enrich_event_market_data(
        event,
        auto_fill_price=auto_fill_price,
        auto_fill_fx=auto_fill_fx,
        auto_fill_fees=auto_fill_fees,
        fee_profile=fee_profile,
        round_shares_to_int=round_shares_to_int,
        cash_amount_is_twd=cash_amount_is_twd,
    )
    existing = load_ledger(ledger_path=ledger_path)
    has_auto_deps = any(_is_auto_deposit_event(ev) for ev in existing)
    combined = [*existing, enriched]

    if auto_deposit_for_buy or has_auto_deps:
        reconciled = reconcile_auto_deposits(combined, allow_margin=allow_margin)
        return save_ledger(reconciled, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)

    synced = reconcile_dividend_shares(combined)
    return save_ledger(synced, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def update_ledger_event(
    updated_event: HistoricalLedgerEvent,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Update an existing event by `event_id` and re-validate the entire ledger."""
    existing = load_ledger(ledger_path=ledger_path)
    found = False
    new_list: List[HistoricalLedgerEvent] = []
    for ev in existing:
        if ev.event_id == updated_event.event_id:
            new_list.append(updated_event)
            found = True
        else:
            new_list.append(ev)
    if not found:
        raise LedgerValidationError(f"找不到事件編號：{updated_event.event_id}")
    return save_ledger(new_list, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def update_ledger_notes(
    note_updates: Dict[str, Optional[str]],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tag_updates: Optional[Dict[str, Optional[str]]] = None,
) -> List[HistoricalLedgerEvent]:
    """Batch-update `note` and/or `strategy_tag` fields by `event_id` without altering accounting numbers."""
    existing = load_ledger(ledger_path=ledger_path)
    tag_map = tag_updates or {}
    updated: List[HistoricalLedgerEvent] = []
    for ev in existing:
        patch: Dict[str, Optional[str]] = {}
        if ev.event_id in note_updates:
            raw_note = note_updates[ev.event_id]
            cleaned = raw_note.strip() if isinstance(raw_note, str) else None
            patch["note"] = cleaned or None
        if ev.event_id in tag_map:
            raw_tag = tag_map[ev.event_id]
            cleaned_tag = raw_tag.strip() if isinstance(raw_tag, str) else None
            if cleaned_tag in (None, "", "未分類"):
                patch["strategy_tag"] = None
            else:
                patch["strategy_tag"] = cleaned_tag
        updated.append(ev.model_copy(update=patch) if patch else ev)
    return save_ledger(updated, ledger_path=ledger_path, validate=False)


def filter_events_by_strategy_tag(
    events: Sequence[HistoricalLedgerEvent],
    tag_filter: str,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Filter ledger events by `strategy_tag` for isolated strategy-bucket analytics (in-memory only).

    If a filtered bucket contains BUY events whose original DEPOSIT had a different or blank tag
    (causing a standalone cash shortfall), strips stale auto-deposits and reconciles exact matching
    auto-deposits in memory (`allow_margin=False`) so standalone principal, ending value, TWR,
    XIRR, and MDD are mathematically exact without mutating the persisted ledger file.
    """
    if not tag_filter or tag_filter == "ALL":
        return list(events)

    if tag_filter == "未分類":
        subset = [ev for ev in events if not (ev.strategy_tag or "").strip()]
    else:
        subset = [ev for ev in events if (ev.strategy_tag or "").strip() == tag_filter]

    if not subset:
        return []

    # If the ledger uses dynamic auto-deposits (or standalone cash is insufficient),
    # strip stale auto-deposits (which may belong to another bucket's BUY) and reconcile
    # exact standalone auto-deposits in memory so neither bucket has phantom cash or negative cash!
    if any(_is_auto_deposit_event(ev) for ev in events):
        non_auto = [ev for ev in subset if not _is_auto_deposit_event(ev)]
        if non_auto:
            try:
                return reconcile_auto_deposits(non_auto, allow_margin=allow_margin)
            except LedgerValidationError:
                pass

    try:
        return validate_ledger_events(subset, allow_margin=False)
    except LedgerValidationError:
        non_auto = [ev for ev in subset if not _is_auto_deposit_event(ev)]
        try:
            return reconcile_auto_deposits(non_auto, allow_margin=allow_margin)
        except LedgerValidationError:
            return sort_ledger_events(subset)


def delete_ledger_event(
    event_id: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Delete a single event by `event_id` and re-validate remaining events."""
    return delete_ledger_events(
        event_ids=[event_id],
        ledger_path=ledger_path,
        allow_margin=allow_margin,
    )


def delete_ledger_events(
    event_ids: Sequence[str],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    allow_margin: bool = False,
    reconcile_deposits: bool = True,
) -> List[HistoricalLedgerEvent]:
    """Atomically delete one or more events by `event_id` and re-validate remaining events.

    If `reconcile_deposits=True` and the ledger uses dynamic auto-deposits (and the user
    deleted a non-auto-deposit event), automatically recalculates remaining auto-deposits
    chronologically. If the user explicitly deleted an auto-deposit while keeping its BUY
    without sufficient cash, validation still blocks it.
    """
    target_set = {eid for eid in event_ids if eid}
    if not target_set:
        raise LedgerValidationError("未勾選任何欲刪除的歷史紀錄。")

    existing = load_ledger(ledger_path=ledger_path)
    deleted_events = [ev for ev in existing if ev.event_id in target_set]
    remaining = [ev for ev in existing if ev.event_id not in target_set]
    if not deleted_events:
        raise LedgerValidationError("找不到欲刪除的事件編號。")

    # Reconcile dynamic auto-deposits if ledger uses them and a real (non-auto-deposit) event was deleted
    had_auto_deps = any(_is_auto_deposit_event(ev) for ev in existing)
    deleted_any_real_event = any(not _is_auto_deposit_event(ev) for ev in deleted_events)
    if reconcile_deposits and had_auto_deps and deleted_any_real_event:
        remaining = reconcile_auto_deposits(remaining, allow_margin=allow_margin)
    else:
        remaining = reconcile_dividend_shares(remaining)

    return save_ledger(remaining, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def export_ledger_to_csv(events: Sequence[HistoricalLedgerEvent]) -> str:
    """Serialize ledger events to UTF-8 CSV string."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for ev in sort_ledger_events(events):
        row = ev.model_dump()
        writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in CSV_COLUMNS})
    return buf.getvalue()


def get_ledger_csv_template() -> str:
    """Return a ready-to-use CSV template with sample historical events."""
    sample_events = [
        HistoricalLedgerEvent(
            event_id="sample-001",
            date="2024-01-05",
            event_type="DEPOSIT",
            cash_amount=100000.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
            note="初始銀行入金",
        ),
        HistoricalLedgerEvent(
            event_id="sample-002",
            date="2024-01-05",
            event_type="BUY",
            ticker="0050.TW",
            name="元大台灣50",
            market="TW",
            shares=500.0,
            price=135.0,
            fee=57.0,
            tax=0.0,
            currency="TWD",
            fx_rate_to_twd=1.0,
            note="買進 0050 零股 500 股",
        ),
    ]
    return export_ledger_to_csv(sample_events)


def _parse_float(raw: Optional[str], default: float = 0.0) -> float:
    if raw is None:
        return default
    cleaned = str(raw).strip().replace(",", "")
    if not cleaned:
        return default
    return float(cleaned)


def import_ledger_from_csv(
    csv_text: str,
    auto_fill_price: bool = True,
    auto_fill_fx: bool = True,
    auto_fill_fees: bool = True,
    fee_profile: BrokerFeeProfile = "YUANTA_STANDARD",
    round_shares_to_int: bool = False,
    auto_deposit_for_buy: bool = False,
    allow_margin: bool = False,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> List[HistoricalLedgerEvent]:
    """Parse broker/user CSV into validated HistoricalLedgerEvent list.

    Missing `event_id` is auto-generated; missing historical `price` (for BUY/SELL) or
    `fx_rate_to_twd` (for USD) is auto-backfilled when enabled. For BUY/SELL rows where
    `shares` is 0/blank and `cash_amount > 0`, `shares` is auto-derived from `cash_amount`.
    """
    cleaned_csv = csv_text.lstrip("\ufeff").strip()
    if not cleaned_csv:
        return []

    reader = csv.DictReader(io.StringIO(cleaned_csv))
    parsed: List[HistoricalLedgerEvent] = []
    for row_idx, row in enumerate(reader, start=2):
        # Skip completely blank lines
        if not any((v or "").strip() for v in row.values()):
            continue

        ev_type_raw = (row.get("event_type") or "").strip().upper()
        if ev_type_raw not in EVENT_SORT_ORDER:
            raise LedgerValidationError(
                f"CSV 第 {row_idx} 列 event_type 無效：`{ev_type_raw}`"
                f"（允許值：{', '.join(EVENT_SORT_ORDER.keys())}）。"
            )

        ev_date = (row.get("date") or "").strip()
        ev_id = (row.get("event_id") or "").strip() or f"ev-{uuid.uuid4().hex[:8]}"
        ticker_val = (row.get("ticker") or "").strip().upper() or None
        name_val = (row.get("name") or "").strip() or None
        market_raw = (row.get("market") or "").strip().upper() or None
        currency_raw = (row.get("currency") or "TWD").strip().upper()
        if currency_raw not in ("TWD", "USD"):
            raise LedgerValidationError(f"CSV 第 {row_idx} 列 currency 無效：`{currency_raw}`（僅支援 TWD / USD）。")

        fx_val = _parse_float(row.get("fx_rate_to_twd"), default=1.0 if currency_raw == "TWD" else 0.0)
        # Temporarily set fx_rate_to_twd to 1.0 if 0.0 so Pydantic accepts it before enrich_event_market_data fills it
        needs_fx_backfill = currency_raw == "USD" and fx_val <= 0.0
        event = HistoricalLedgerEvent(
            event_id=ev_id,
            date=ev_date,
            event_type=ev_type_raw,  # type: ignore[arg-type]
            ticker=ticker_val,
            name=name_val,
            market=market_raw,  # type: ignore[arg-type]
            shares=_parse_float(row.get("shares"), default=0.0),
            price=_parse_float(row.get("price"), default=0.0),
            cash_amount=_parse_float(row.get("cash_amount"), default=0.0),
            fee=_parse_float(row.get("fee"), default=0.0),
            tax=_parse_float(row.get("tax"), default=0.0),
            currency=currency_raw,  # type: ignore[arg-type]
            fx_rate_to_twd=1.0 if needs_fx_backfill else fx_val,
            note=(row.get("note") or "").strip() or None,
            strategy_tag=(
                None
                if ((row.get("strategy_tag") or "").strip() in ("", "未分類"))
                else (row.get("strategy_tag") or "").strip()
            ),
        )
        enriched = enrich_event_market_data(
            event,
            auto_fill_price=auto_fill_price,
            auto_fill_fx=auto_fill_fx or needs_fx_backfill,
            auto_fill_fees=auto_fill_fees,
            fee_profile=fee_profile,
            round_shares_to_int=round_shares_to_int,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        parsed.append(enriched)

    if auto_deposit_for_buy:
        return reconcile_auto_deposits(parsed, allow_margin=allow_margin)
    return validate_ledger_events(reconcile_dividend_shares(parsed), allow_margin=allow_margin)


def merge_and_save_csv_import(
    csv_text: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    replace_existing: bool = False,
    auto_fill_price: bool = True,
    auto_fill_fx: bool = True,
    auto_fill_fees: bool = True,
    fee_profile: BrokerFeeProfile = "YUANTA_STANDARD",
    round_shares_to_int: bool = False,
    auto_deposit_for_buy: bool = False,
    allow_margin: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Import CSV events, optionally merge with existing ledger, validate, and persist."""
    imported = import_ledger_from_csv(
        csv_text=csv_text,
        auto_fill_price=auto_fill_price,
        auto_fill_fx=auto_fill_fx,
        auto_fill_fees=auto_fill_fees,
        fee_profile=fee_profile,
        round_shares_to_int=round_shares_to_int,
        auto_deposit_for_buy=auto_deposit_for_buy,
        allow_margin=allow_margin,
    )
    if replace_existing:
        return save_ledger(imported, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)

    existing = load_ledger(ledger_path=ledger_path)
    existing_ids = {ev.event_id for ev in existing}
    merged = list(existing)
    for ev in imported:
        if ev.event_id in existing_ids:
            ev = ev.model_copy(update={"event_id": f"{ev.event_id}-{uuid.uuid4().hex[:4]}"})
        merged.append(ev)
    if auto_deposit_for_buy or any(_is_auto_deposit_event(ev) for ev in merged):
        merged = reconcile_auto_deposits(merged, allow_margin=allow_margin)
    return save_ledger(merged, ledger_path=ledger_path, validate=True, allow_margin=allow_margin)


def generate_event_id() -> str:
    """Create a short unique event identifier."""
    return f"ev-{uuid.uuid4().hex[:8]}"
