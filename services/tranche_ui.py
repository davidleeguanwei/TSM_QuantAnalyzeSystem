"""Streamlit UI panel for recording system investment recommendations & tracking sell maturity."""

from __future__ import annotations

from datetime import date
from typing import List, Optional

import pandas as pd
import streamlit as st

from engines.regime_filter import MarketRegimeState
from models.schemas import AssetModeType, FinalStockReport, HistoricalLedgerEvent, MarketType, QuantCheckResult
from services.fx_fetcher import get_fx_rate_to_twd, lookup_ticker_name
from services.portfolio_store import (
    DEFAULT_LEDGER_PATH,
    add_ledger_event,
    generate_event_id,
)
from services.tranche_tracker import (
    DEFAULT_TRANCHES_PATH,
    TrancheAllocationItem,
    add_trading_days,
    close_strategy_tranche,
    count_remaining_trading_days,
    delete_strategy_tranche,
    find_due_tranches,
    load_tranches,
    record_strategy_tranche,
)


def _sync_tranche_to_historical_ledger(
    items: List[TrancheAllocationItem],
    market: MarketType,
    entry_date_str: str,
    note_prefix: str,
) -> tuple[int, List[str]]:
    """Optionally write recorded BUY recommendations into data/historical_ledger.json."""
    added_count = 0
    warnings: List[str] = []
    fx_rate = 1.0
    if market == "US":
        try:
            fx_rate = get_fx_rate_to_twd("USD", entry_date_str)
        except Exception:
            fx_rate = 32.0

    for item in items:
        if item.invested_amount_twd <= 0.0:
            continue
        currency = "TWD" if market == "TW" else "USD"
        cash_local = item.invested_amount_twd if market == "TW" else round(item.invested_amount_twd / fx_rate, 2)
        resolved_name = item.name or lookup_ticker_name(item.ticker, market)
        ev = HistoricalLedgerEvent(
            event_id=generate_event_id(),
            date=entry_date_str,
            event_type="BUY",
            ticker=item.ticker,
            name=resolved_name,
            market=market,
            shares=0.0,
            price=0.0,
            cash_amount=cash_local,
            fee=0.0,
            tax=0.0,
            currency=currency,
            fx_rate_to_twd=1.0 if market == "TW" else fx_rate,
            note=f"{note_prefix}｜買入 {resolved_name} ({item.ticker}) 投入 NT${item.invested_amount_twd:,.0f}",
        )
        try:
            add_ledger_event(
                ev,
                ledger_path=DEFAULT_LEDGER_PATH,
                auto_deposit_on_buy=True,
                auto_compute_fee=True,
                fee_profile="YUANTA_STANDARD",
            )
            added_count += 1
        except Exception as exc:
            warnings.append(f"{item.ticker} 同步帳本失敗：{exc}")
    return added_count, warnings


def render_strategy_tranche_panel(
    quant_results: List[QuantCheckResult],
    reports: List[FinalStockReport],
    market_code: str,
    asset_mode: AssetModeType = "STOCK",
    regime_state: Optional[MarketRegimeState] = None,
) -> None:
    """Render the recommendation recording & holding-period maturity sell tracker panel."""
    st.divider()
    st.subheader("📌 系統建議投入紀錄與持有期到期提醒")

    due_tranches = find_due_tranches(path=DEFAULT_TRANCHES_PATH)
    if due_tranches:
        due_desc = "；".join(
            f"`{t.tranche_id}` ({t.market}｜到期 {t.planned_exit_date}｜{', '.join(i.ticker for i in t.items)})"
            for t in due_tranches
        )
        st.warning(
            f"🔔 **有 {len(due_tranches)} 筆系統建議投入梯次已達持有期到期日，建議執行賣出平倉**：{due_desc}",
            title="持有期到期賣出提醒",
        )

    passed_quant = [q for q in quant_results if q.is_statistically_submartingale and (q.target_vol_weight or 0.0) > 0.0]
    name_by_ticker = {r.ticker: r.name for r in reports}

    # --- 1. One-click record current recommendations ---
    with st.expander(
        f"✅ 記錄本次系統建議投入（目前有 {len(passed_quant)} 檔通過 7 大關可配置標的）",
        expanded=bool(passed_quant),
        key="tranche_record_expander",
    ):
        if not passed_quant:
            st.caption("目前尚無通過 7 大關的掃描結果；請先執行線上掃描或載入今日報告，即可一鍵記錄投入並設定到期賣出提醒。")
        else:
            budget_cap = regime_state.risk_multiplier if regime_state is not None else 1.0
            raw_sum = sum(q.target_vol_weight or 0.0 for q in passed_quant)
            scale = (budget_cap / raw_sum) if (raw_sum > budget_cap and raw_sum > 0.0) else 1.0

            rc1, rc2, rc3 = st.columns([1.1, 1.1, 1.2])
            total_budget_twd = rc1.number_input(
                "本次預計投入總資金 (TWD)",
                min_value=1000.0,
                max_value=100_000_000.0,
                value=100_000.0,
                step=10_000.0,
                key="tranche_invest_twd",
            )
            holding_days = rc2.segmented_control(
                "持有期 (交易日)",
                options=[21, 63, 126],
                default=63,
                key="tranche_holding_days",
            )
            holding_days_val = int(holding_days or 63)
            entry_dt = rc3.date_input("進場日期", value=date.today(), key="tranche_entry_date")
            planned_exit = add_trading_days(entry_dt, holding_days_val)
            st.caption(
                f"📅 預計持有滿 **{holding_days_val} 個交易日** → 預計到期賣出提醒日：**`{planned_exit.isoformat()}`**"
            )

            preview_items: List[TrancheAllocationItem] = []
            preview_rows = []
            for q in passed_quant:
                eff_w = (q.target_vol_weight or 0.0) * scale
                alloc_twd = round(total_budget_twd * eff_w, 0)
                t_name = name_by_ticker.get(q.ticker) or q.ticker
                preview_items.append(
                    TrancheAllocationItem(
                        ticker=q.ticker,
                        name=t_name,
                        weight_pct=round(eff_w, 4),
                        invested_amount_twd=alloc_twd,
                    )
                )
                preview_rows.append(
                    {
                        "代號": q.ticker,
                        "名稱": t_name,
                        "建議權重": f"{eff_w:.1%}",
                        "預估配置金額 (TWD)": f"NT${alloc_twd:,.0f}",
                    }
                )

            cash_keep = max(0.0, total_budget_twd - sum(i.invested_amount_twd for i in preview_items))
            preview_rows.append(
                {
                    "代號": "CASH",
                    "名稱": "保留防禦現金",
                    "建議權重": f"{(cash_keep / total_budget_twd if total_budget_twd > 0 else 0.0):.1%}",
                    "預估配置金額 (TWD)": f"NT${cash_keep:,.0f}",
                }
            )
            st.table(
                pd.DataFrame(preview_rows),
                border="horizontal",
                width="stretch",
                hide_index=True,
                alt="本次系統建議投入各標的權重與配置金額預覽",
            )

            opt_c1, opt_c2 = st.columns([1.4, 1.0])
            sync_ledger = opt_c1.checkbox(
                "同步寫入「歷史投資績效帳本」(自動以當日收盤價與元大手續費建立 BUY 紀錄)",
                value=False,
                key="tranche_sync_ledger",
            )
            tranche_note = opt_c2.text_input(
                "備註（選填）",
                value="",
                placeholder="例如：2026/12 月度輪動梯次",
                key="tranche_note_input",
            )

            if st.button(
                "💾 確認記錄本次系統建議投入（啟用到期賣出通知）",
                type="primary",
                width="stretch",
                key="tranche_save_btn",
            ):
                resolved_mkt: MarketType = (
                    "US" if market_code == "US" else ("TW" if market_code == "TW" else passed_quant[0].market)
                )
                synced_ok = False
                if sync_ledger:
                    added_n, warns = _sync_tranche_to_historical_ledger(
                        items=preview_items,
                        market=resolved_mkt,
                        entry_date_str=entry_dt.isoformat(),
                        note_prefix=tranche_note.strip() or f"系統建議投入({holding_days_val}D)",
                    )
                    synced_ok = added_n > 0
                    for w in warns:
                        st.warning(w)
                saved = record_strategy_tranche(
                    market=resolved_mkt,
                    asset_mode=asset_mode,
                    items=preview_items,
                    total_invested_twd=sum(i.invested_amount_twd for i in preview_items),
                    holding_trading_days=holding_days_val,
                    entry_date=entry_dt,
                    regime_at_entry=regime_state.regime if regime_state is not None else "BULL",
                    note=tranche_note.strip() or None,
                    synced_to_ledger=synced_ok,
                    path=DEFAULT_TRANCHES_PATH,
                )
                st.success(
                    f"已記錄系統投入梯次 `{saved.tranche_id}`！到期日 `{saved.planned_exit_date}` 到來時，每日 09:00 排程將自動發送賣出提醒至您的 Telegram。"
                )
                st.rerun()

    # --- 2. Open & Closed Tranches Table ---
    all_tranches = load_tranches(DEFAULT_TRANCHES_PATH)
    if all_tranches:
        today = date.today()
        rows = []
        for t in all_tranches:
            rem_days = count_remaining_trading_days(today, date.fromisoformat(t.planned_exit_date))
            if t.status == "CLOSED":
                status_badge = f"⚪ 已平倉 ({t.closed_date or ''})"
                rem_str = "—"
            elif rem_days <= 0:
                status_badge = "🔔 已到期・建議賣出"
                rem_str = f"已到期 ({rem_days} 日)"
            else:
                status_badge = "🟢 持有中"
                rem_str = f"剩 {rem_days} 交易日"

            combo = "、".join(f"{i.ticker}({i.weight_pct:.0%})" for i in t.items)
            rows.append(
                {
                    "梯次代號": t.tranche_id,
                    "狀態": status_badge,
                    "市場/模式": f"{t.market}/{t.asset_mode}",
                    "進場日": t.entry_date,
                    "預計到期日": t.planned_exit_date,
                    "剩餘天數": rem_str,
                    "投入金額 (TWD)": f"NT${t.total_invested_twd:,.0f}",
                    "配置組合": combo,
                    "同步帳本": "✅" if t.synced_to_ledger else "—",
                }
            )
        st.table(
            pd.DataFrame(rows),
            border="horizontal",
            width="stretch",
            hide_index=True,
            alt="已記錄之系統建議投入梯次與持有期到期狀態總表",
        )

        open_tranches = [t for t in all_tranches if t.status == "OPEN"]
        m_c1, m_c2, m_c3 = st.columns([1.6, 1.0, 1.0], vertical_alignment="bottom")
        selected_id = m_c1.selectbox(
            "選擇梯次執行平倉或刪除",
            options=[t.tranche_id for t in all_tranches],
            format_func=lambda tid: next(
                (
                    f"{t.tranche_id}｜{t.status}｜到期 {t.planned_exit_date}｜{', '.join(i.ticker for i in t.items)}"
                    for t in all_tranches
                    if t.tranche_id == tid
                ),
                tid,
            ),
            key="tranche_manage_select",
        )
        is_open_selected = any(t.tranche_id == selected_id for t in open_tranches)
        if m_c2.button(
            "✅ 標記已賣出平倉",
            disabled=not is_open_selected,
            width="stretch",
            key="tranche_close_btn",
        ):
            close_strategy_tranche(selected_id, path=DEFAULT_TRANCHES_PATH)
            st.success(f"已將梯次 `{selected_id}` 標記為已賣出平倉，後續排程不再發送到期提醒。")
            st.rerun()

        if m_c3.button("🗑️ 刪除該梯次紀錄", width="stretch", key="tranche_delete_btn"):
            delete_strategy_tranche(selected_id, path=DEFAULT_TRANCHES_PATH)
            st.info(f"已刪除梯次紀錄 `{selected_id}`。")
            st.rerun()
    else:
        st.caption("目前尚無已記錄的系統投入梯次。")
