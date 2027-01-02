"""Streamlit UI tab for Historical Portfolio Analytics & Attribution (07_HISTORICAL_PORTFOLIO_ANALYTICS_SPEC).

Strictly separated from core accounting/math logic in `engines/portfolio_tracker.py` and
persistence/validation logic in `services/portfolio_store.py`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engines.portfolio_tracker import analyze_historical_portfolio
from engines.quant_filter import QuantConfig, evaluate_batch
from engines.regime_filter import (
    DEFAULT_BENCHMARK_BY_MARKET,
    MarketRegimeState,
    classify_market_regime,
)
from models.schemas import (
    CurrencyType,
    EventType,
    HistoricalLedgerEvent,
    HistoricalPortfolioReport,
    MarketType,
    QuantCheckResult,
)
from services.fx_fetcher import has_cjk_characters, lookup_ticker_name
from services.metrics_guide_ui import (
    render_historical_portfolio_guide,
    render_live_screening_guide,
)
from services.portfolio_store import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_STRATEGY_TAGS,
    PAPER_LEDGER_PATH,
    TW_PAPER_LEDGER_PATH,
    BrokerFeeProfile,
    LedgerValidationError,
    add_ledger_event,
    apply_split_alignment,
    delete_ledger_events,
    export_ledger_to_csv,
    filter_events_by_strategy_tag,
    generate_event_id,
    get_ledger_csv_template,
    load_ledger,
    merge_and_save_csv_import,
    reconcile_and_save_auto_deposits,
    save_ledger,
    update_ledger_notes,
)
from services.report_formatter import generate_historical_portfolio_markdown_report
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock
from services.watchlist_sync import LAST_SYNC_STATUS, resolve_github_token

REGIME_DISPLAY_LABELS: Dict[str, str] = {
    "BULL": "BULL (多頭擴張)",
    "SIDEWAYS": "SIDEWAYS (盤整警戒)",
    "BEAR": "BEAR (空頭防禦)",
}


def _build_nav_comparison_fig(report: HistoricalPortfolioReport) -> go.Figure:
    """Plot Portfolio TWR Unit NAV vs. Benchmark normalized NAV."""
    fig = go.Figure()
    if not report.nav_series:
        return fig

    dates = [p.date for p in report.nav_series]
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[p.unit_nav for p in report.nav_series],
            mode="lines",
            name="個人組合 TWR 單位淨值 (排除出入金)",
            line=dict(color="#10ac84", width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[p.benchmark_nav for p in report.nav_series],
            mode="lines",
            name=f"同期基準指數 ({report.benchmark_ticker})",
            line=dict(color="#576574", width=2.0, dash="dash"),
        )
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#b2bec3", line_width=1)
    fig.update_layout(
        title="歷史時間加權單位淨值曲線 (TWR NAV vs. 大盤基準)",
        xaxis_title="日期",
        yaxis_title="單位淨值 (初始 = 1.0)",
        hovermode="x unified",
        template="plotly_white",
        height=390,
        margin=dict(t=72, b=135, l=48, r=16),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.36,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_principal_vs_value_fig(report: HistoricalPortfolioReport) -> go.Figure:
    """Plot cumulative net external principal vs. total portfolio market value (TWD)."""
    fig = go.Figure()
    if not report.nav_series:
        return fig

    dates = [p.date for p in report.nav_series]
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[p.cumulative_net_principal_twd for p in report.nav_series],
            mode="lines",
            name="累積外部淨投入本金 (TWD)",
            line=dict(color="#576574", width=2.0, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[p.post_flow_value_twd for p in report.nav_series],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(46, 134, 222, 0.16)",
            name="帳戶總資產市值 (持股 + 現金，TWD)",
            line=dict(color="#2e86de", width=2.5),
        )
    )
    fig.update_layout(
        title="累積淨投入本金 vs. 帳戶總資產市值成長軌跡",
        xaxis_title="日期",
        yaxis_title="新台幣 (TWD)",
        hovermode="x unified",
        template="plotly_white",
        height=390,
        margin=dict(t=72, b=135, l=48, r=16),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.36,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_underwater_drawdown_fig(report: HistoricalPortfolioReport) -> go.Figure:
    """Plot historical underwater drawdown (%) based on TWR unit NAV."""
    fig = go.Figure()
    if not report.nav_series:
        return fig

    dates = [p.date for p in report.nav_series]
    dds = [p.drawdown_pct * 100.0 for p in report.nav_series]
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=dds,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(238, 82, 83, 0.22)",
            line=dict(color="#ee5253", width=1.8),
            name="水下回撤 (%)",
        )
    )
    fig.update_layout(
        title=f"歷史水下回撤曲線 (MDD: {report.portfolio_max_drawdown:.2%}｜區間：{report.max_drawdown_period})",
        xaxis_title="日期",
        yaxis_title="回撤幅度 (%)",
        hovermode="x unified",
        template="plotly_white",
        height=300,
        margin=dict(t=72, b=135, l=48, r=16),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.36,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _run_holdings_submartingale_check(
    report: HistoricalPortfolioReport,
) -> tuple[List[QuantCheckResult], Dict[MarketType, MarketRegimeState], List[str]]:
    """Run v2.0 Quant & Regime diagnostics on all currently held positions (`current_shares > 0`)."""
    active_positions = [a for a in report.asset_summaries if a.current_shares > 1e-8]
    by_market: Dict[MarketType, List[str]] = {"TW": [], "US": []}
    for pos in active_positions:
        by_market[pos.market].append(pos.ticker)

    all_quant: List[QuantCheckResult] = []
    regime_map: Dict[MarketType, MarketRegimeState] = {}
    errors: List[str] = []

    for mkt, tickers in by_market.items():
        if not tickers:
            continue
        fetcher = fetch_tw_stock if mkt == "TW" else fetch_us_stock
        bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[mkt]
        regime_state: Optional[MarketRegimeState] = None
        try:
            bm_bundle = fetcher(ticker=bm_ticker, lookback_days=400, fetch_news=False, use_cache=True)
            regime_state = classify_market_regime(
                benchmark_prices=bm_bundle.prices,
                market=mkt,
                benchmark_ticker=bm_bundle.ticker,
            )
            regime_map[mkt] = regime_state
        except Exception as exc:
            errors.append(f"{mkt} 基準指數 {bm_ticker} 體制判定失敗：{exc}")

        bundles = []
        for sym in tickers:
            try:
                bundles.append(fetcher(ticker=sym, lookback_days=365, fetch_news=False, use_cache=True))
            except Exception as exc:
                errors.append(f"{sym} 抓取近一年還原行情失敗：{exc}")

        if bundles:
            cfg = QuantConfig(asset_mode="STOCK", enforce_liquidity_guard=False, enforce_fdr=False)
            results = evaluate_batch(
                bundles=bundles,
                config=cfg,
                market_regime=(regime_state.regime if regime_state is not None else None),
            )
            all_quant.extend(results)

    all_quant.sort(key=lambda q: q.quant_score, reverse=True)
    return all_quant, regime_map, errors


def _render_ledger_management_section(
    events: List[HistoricalLedgerEvent],
    allow_margin: bool,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    key_prefix: str = "hp",
    state_prefix: str = "hist",
    is_paper: bool = False,
) -> List[HistoricalLedgerEvent]:
    """Render single-event entry form, CSV batch import/export, and ledger table."""
    ledger_rel_path = (
        f"data/{ledger_path.name}" if is_paper else "data/historical_ledger.json"
    )
    ledger_label = (
        "台股模擬交易帳本"
        if (is_paper and ledger_path.name == "tw_paper_ledger.json")
        else ("美股模擬交易帳本" if is_paper else "真實歷史帳本")
    )
    record_label = "模擬交易紀錄" if is_paper else "真實歷史紀錄"
    file_stem = ledger_path.stem if is_paper else "historical_ledger"
    report_state_key = f"{state_prefix}_portfolio_report"
    comp_state_key = f"{state_prefix}_strategy_comparison"

    with st.expander(
        f"📒 {ledger_label}管理（新增 / 匯入 / 刪除）",
        expanded=True,
        key=f"{key_prefix}_ledger_expander",
    ):
        st.caption(f"目前帳本共 **{len(events)}** 筆{record_label}（檔案：`{ledger_rel_path}`；操作新增、匯入或刪除時會維持展開狀態）。")
        _gh_tok = resolve_github_token()
        _last_sync = LAST_SYNC_STATUS.get(ledger_rel_path)
        if _gh_tok:
            if _last_sync and _last_sync.get("ok"):
                st.caption(
                    f"☁️ **私人 GitHub 雲端自動備份：已啟用**（最近同步成功：`{_last_sync.get('synced_at')}`，每次異動自動 commit 保留永久版本紀錄）"
                )
            elif _last_sync and _last_sync.get("error"):
                st.warning(f"⚠️ 帳本已儲存於本機，但上次 GitHub 雲端同步失敗：{_last_sync.get('error')}")
            else:
                st.caption(
                    "☁️ **私人 GitHub 雲端自動備份：已就緒**（新增、編輯、刪除或匯入帳本時將自動同步回私人 Repo，不怕雲端重啟遺失）"
                )
        else:
            st.caption(
                "💾 目前僅儲存於本機檔案（若於 Streamlit Cloud 使用，請確認已於 Secrets 設定 `GITHUB_TOKEN` 以啟用自動備份）。"
            )
        col_form, col_csv = st.columns([1.35, 1.0])

        with col_form:
            st.markdown(f"##### ➕ 登錄單筆{record_label}")
            with st.form(f"{state_prefix}_portfolio_add_event_form", clear_on_submit=False):
                r1c1, r1c2, r1c3 = st.columns(3)
                ev_date = r1c1.date_input("交易 / 發生日期", value=date.today(), key=f"{key_prefix}_ev_date")
                event_type_labels: Dict[EventType, str] = {
                    "DEPOSIT": "DEPOSIT (外部入金)",
                    "WITHDRAW": "WITHDRAW (外部提領)",
                    "BUY": "BUY (買入股票)",
                    "SELL": "SELL (賣出股票)",
                    "DIVIDEND": "DIVIDEND (現金股息)",
                    "INCOME": "INCOME (退稅/利息/其他收益)",
                }
                ev_type: EventType = r1c2.selectbox(
                    "事件類型",
                    options=list(event_type_labels.keys()),
                    index=2,
                    format_func=lambda k: event_type_labels[k],
                    help="退稅、證券戶利息等非外部本金收益請選 INCOME；系統歷史收盤價已自動還原拆併股。",
                    key=f"{key_prefix}_ev_type",
                )
                currency: CurrencyType = r1c3.selectbox(
                    "交易幣別",
                    options=["TWD", "USD"],
                    index=1 if is_paper else 0,
                    key=f"{key_prefix}_ev_currency",
                )

                r2c1, r2c2, r2c3 = st.columns(3)
                ticker = r2c1.text_input(
                    "標的代號 (出入金可留空)",
                    placeholder="如 JNJ / LRCX / VOO" if is_paper else "如 0050.TW / 2330 / VOO",
                    key=f"{key_prefix}_ev_ticker",
                )
                market_opt = r2c2.selectbox(
                    "市場別",
                    options=["自動判斷", "TW", "US"],
                    index=2 if is_paper else 0,
                    key=f"{key_prefix}_ev_market",
                )
                shares = r2c3.number_input(
                    "股數 (BUY/SELL 留 0 用金額反推；DIVIDEND 自動計算)",
                    min_value=0.0,
                    value=0.0,
                    step=1.0,
                    format="%.4f",
                    key=f"{key_prefix}_ev_shares",
                )

                r3c1, r3c2, r3c3 = st.columns(3)
                price = r3c1.number_input(
                    "成交單價 (留 0 依金額反推或回溯收盤價)",
                    min_value=0.0,
                    value=0.0,
                    step=1.0,
                    format="%.4f",
                    key=f"{key_prefix}_ev_price",
                )
                cash_amount = r3c2.number_input(
                    "現金 / 含費總投入或實拿金額 (當地幣別)",
                    min_value=0.0,
                    value=0.0,
                    step=1000.0,
                    format="%.2f",
                    key=f"{key_prefix}_ev_cash",
                )
                fx_rate = r3c3.number_input(
                    "當日對台幣匯率 (USD 填 1.0 自動回溯)",
                    min_value=0.01,
                    value=1.0,
                    step=0.1,
                    format="%.4f",
                    key=f"{key_prefix}_ev_fx",
                )

                r4c1, r4c2, r4c3, r4c4 = st.columns([0.9, 0.9, 1.1, 1.1])
                fee = r4c1.number_input("手續費 (當地幣別)", min_value=0.0, value=0.0, step=1.0, key=f"{key_prefix}_ev_fee")
                tax = r4c2.number_input("稅負 (當地幣別)", min_value=0.0, value=0.0, step=1.0, key=f"{key_prefix}_ev_tax")
                existing_custom_tags = sorted(
                    {
                        (ev.strategy_tag or "").strip()
                        for ev in events
                        if (ev.strategy_tag or "").strip() and (ev.strategy_tag or "").strip() not in DEFAULT_STRATEGY_TAGS
                    }
                )
                tag_choices = DEFAULT_STRATEGY_TAGS + existing_custom_tags
                default_tag_idx = tag_choices.index("主動下鞅策略") if (is_paper and "主動下鞅策略" in tag_choices) else 0
                strategy_tag_sel = r4c3.selectbox(
                    "🏷️ 策略分組標籤",
                    options=tag_choices,
                    index=default_tag_idx,
                    help="用來區分『核心被動 DCA』與『主動下鞅策略』等不同帳戶策略，日後可在下方一鍵分組對比績效（免刪紀錄）。",
                    key=f"{key_prefix}_ev_strategy_tag",
                )
                note = r4c4.text_input("備註", placeholder="例如：IBKR Paper 模擬買進" if is_paper else "例如：薪資入金 / 定期買進", key=f"{key_prefix}_ev_note")

                opt_c1, opt_c2 = st.columns(2)
                auto_fill_mkt = opt_c1.checkbox("單價/匯率留空時自動回溯歷史收盤與匯率", value=True, key=f"{key_prefix}_auto_mkt")
                auto_fill_fee = opt_c2.checkbox("手續費/稅為 0 時自動套用元大證券費率", value=(not is_paper), key=f"{key_prefix}_auto_fee")

                fee_profile_map: Dict[str, BrokerFeeProfile] = {
                    "元大證券・一般電子單 (台股 0.1425%×6折 零股$1/整張$20；美股 0.1% 低消 US$1)": "YUANTA_STANDARD",
                    "元大證券・定期定額/日日扣 (台股買進 $1；美股買進 0.1% 上限 US$1；賣出比照一般單)": "YUANTA_DCA",
                }
                fee_profile_label = st.selectbox(
                    "預設券商手續費規則",
                    options=list(fee_profile_map.keys()),
                    index=0,
                    key=f"{key_prefix}_fee_profile",
                )
                selected_fee_profile: BrokerFeeProfile = fee_profile_map[fee_profile_label]

                opt_c3, opt_c4 = st.columns(2)
                round_tw_int = opt_c3.checkbox("金額反推股數時，台股無條件捨去至整數股 (1 股)", value=True, key=f"{key_prefix}_round_tw_int")
                auto_deposit = opt_c4.checkbox(
                    "依時序動態補足不足的 DEPOSIT 入金（優先扣除賣出／股息餘額）",
                    value=True,
                    key=f"{key_prefix}_auto_deposit",
                )
                st.caption("💡 複委託台幣交割：美股事件於上方「幣別」選擇 TWD，系統即會自動依當日匯率換算為 USD 記錄；選 USD 則直接以美金記錄。")

                submitted = st.form_submit_button(f"💾 寫入{ledger_label}", type="primary", width="stretch")
                if submitted:
                    try:
                        resolved_mkt: Optional[MarketType] = (
                            None if market_opt == "自動判斷" else market_opt  # type: ignore[assignment]
                        )
                        new_ev = HistoricalLedgerEvent(
                            event_id=generate_event_id(),
                            date=ev_date.isoformat(),
                            event_type=ev_type,
                            ticker=ticker.strip().upper() or None,
                            market=resolved_mkt,
                            shares=float(shares),
                            price=float(price),
                            cash_amount=float(cash_amount),
                            fee=float(fee),
                            tax=float(tax),
                            currency=currency,
                            fx_rate_to_twd=float(fx_rate),
                            note=note.strip() or None,
                            strategy_tag=None if strategy_tag_sel == "未分類" else strategy_tag_sel,
                        )
                        events = add_ledger_event(
                            new_ev,
                            ledger_path=ledger_path,
                            allow_margin=allow_margin,
                            auto_fill_price=auto_fill_mkt,
                            auto_fill_fx=auto_fill_mkt,
                            auto_fill_fees=auto_fill_fee,
                            fee_profile=selected_fee_profile,
                            round_shares_to_int=round_tw_int,
                            auto_deposit_for_buy=auto_deposit,
                            cash_amount_is_twd=False,
                        )
                        st.session_state[report_state_key] = None
                        st.success(f"已成功寫入{record_label} `{new_ev.event_id}`（目前共 {len(events)} 筆）。")
                    except LedgerValidationError as exc:
                        st.error(str(exc), title="帳務檢核未通過")
                    except Exception as exc:
                        st.error(f"寫入事件失敗：{exc}", title="系統錯誤")

        with col_csv:
            st.markdown("##### 📤 CSV 券商對帳單批次匯入 / 匯出")
            st.caption("提示：CSV 中的 BUY / SELL 欄位若只填 `cash_amount`（投入或賣出金額）而留空 `shares` 與 `price`，系統會自動依該日歷史收盤價推算股數。")
            st.download_button(
                "📄 下載標準 CSV 匯入範本",
                data=get_ledger_csv_template().encode("utf-8-sig"),
                file_name=f"{file_stem}_template.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_dl_template",
            )
            uploaded_csv = st.file_uploader(
                f"上傳{ledger_label} CSV 檔案",
                type=["csv"],
                key=f"{key_prefix}_csv_uploader",
            )
            replace_mode = st.checkbox("覆蓋現有帳本（未勾選則合併追加）", value=False, key=f"{key_prefix}_csv_replace")
            csv_auto_fill = st.checkbox("匯入時自動回補缺漏歷史收盤價與匯率", value=True, key=f"{key_prefix}_csv_autofill")
            csv_auto_fee = st.checkbox("匯入時手續費/稅為 0 自動套用元大證券費率", value=(not is_paper), key=f"{key_prefix}_csv_autofee")
            csv_round_int = st.checkbox("金額反推股數時，台股取整數股 (1 股)", value=True, key=f"{key_prefix}_csv_round_int")
            csv_auto_dep = st.checkbox("CSV 中的 BUY 自動補記同日 DEPOSIT 入金", value=False, key=f"{key_prefix}_csv_auto_dep")
            if st.button("📥 執行 CSV 匯入與帳務檢核", width="stretch", key=f"{key_prefix}_csv_import_btn"):
                if uploaded_csv is None:
                    st.warning("請先選擇要上傳的 CSV 檔案。")
                else:
                    try:
                        csv_str = uploaded_csv.read().decode("utf-8-sig", errors="ignore")
                        events = merge_and_save_csv_import(
                            csv_text=csv_str,
                            ledger_path=ledger_path,
                            replace_existing=replace_mode,
                            auto_fill_price=csv_auto_fill,
                            auto_fill_fx=csv_auto_fill,
                            auto_fill_fees=csv_auto_fee,
                            fee_profile=selected_fee_profile,
                            round_shares_to_int=csv_round_int,
                            auto_deposit_for_buy=csv_auto_dep,
                            allow_margin=allow_margin,
                        )
                        st.session_state[report_state_key] = None
                        st.success(f"CSV 匯入並通過帳務檢核！目前帳本共 {len(events)} 筆紀錄。")
                    except LedgerValidationError as exc:
                        st.error(str(exc), title="CSV 帳務檢核失敗")
                    except Exception as exc:
                        st.error(f"CSV 解析失敗：{exc}", title="匯入錯誤")

            if events:
                st.download_button(
                    f"⬇️ 匯出目前完整{ledger_label} (.csv)",
                    data=export_ledger_to_csv(events).encode("utf-8-sig"),
                    file_name=f"{file_stem}_{date.today().isoformat()}.csv",
                    mime="text/csv",
                    width="stretch",
                    key=f"{key_prefix}_dl_current_csv",
                )

        if events:
            # Backfill missing names, and upgrade ASCII-only TW names to Traditional Chinese
            updated_any_name = False
            enriched_display_events: List[HistoricalLedgerEvent] = []
            for ev in events:
                if ev.ticker:
                    mkt: MarketType = ev.market or (
                        "TW" if (ev.ticker.endswith(".TW") or ev.ticker.endswith(".TWO") or ev.ticker.isdigit()) else "US"
                    )
                    needs_name = not (ev.name or "").strip()
                    needs_tw_zh_upgrade = (mkt == "TW") and not has_cjk_characters(ev.name)
                    if needs_name or needs_tw_zh_upgrade:
                        resolved_name = lookup_ticker_name(ev.ticker, mkt)
                        if resolved_name and resolved_name != ev.ticker and resolved_name != ev.name:
                            if needs_name or has_cjk_characters(resolved_name):
                                ev = ev.model_copy(update={"name": resolved_name})
                                updated_any_name = True
                enriched_display_events.append(ev)
            if updated_any_name:
                try:
                    events = save_ledger(
                        enriched_display_events,
                        ledger_path=ledger_path,
                        validate=False,
                    )
                except Exception:
                    events = enriched_display_events

            st.divider()
            hdr_c1, hdr_c2 = st.columns([2.2, 1.0], vertical_alignment="center")
            hdr_c1.markdown(f"##### 📋 {ledger_label}明細表")
            select_all_del = hdr_c2.checkbox("☑️ 全選所有紀錄以供刪除", value=False, key=f"{key_prefix}_select_all_del")
            st.caption("可直接雙擊「策略分組」或「備註」欄位修改後點擊儲存；或勾選左側「刪除」方框多選／全選後刪除。")

            all_tag_opts = list(
                dict.fromkeys(
                    DEFAULT_STRATEGY_TAGS
                    + [(ev.strategy_tag or "").strip() for ev in events if (ev.strategy_tag or "").strip()]
                )
            )
            df_ledger = pd.DataFrame([ev.model_dump() for ev in events]).drop(columns=["event_id"], errors="ignore")
            df_ledger["note"] = df_ledger["note"].fillna("")
            if "strategy_tag" not in df_ledger.columns:
                df_ledger["strategy_tag"] = "未分類"
            else:
                df_ledger["strategy_tag"] = df_ledger["strategy_tag"].fillna("").apply(lambda x: x.strip() or "未分類")
            # Place strategy_tag BEFORE note so the strategy bucket is always clearly visible without clipping
            ordered_cols = [c for c in df_ledger.columns if c not in ("strategy_tag", "note")] + ["strategy_tag", "note"]
            df_ledger = df_ledger[ordered_cols]
            df_ledger.insert(0, "選取刪除", select_all_del)

            read_only_cols = [col for col in df_ledger.columns if col not in ("選取刪除", "note", "strategy_tag")]
            edited_df = st.data_editor(
                df_ledger,
                width="stretch",
                hide_index=True,
                disabled=read_only_cols,
                column_config={
                    "選取刪除": st.column_config.CheckboxColumn("刪除", help="勾選欲刪除的紀錄", default=False, width="small"),
                    "date": st.column_config.TextColumn("交易日期"),
                    "event_type": st.column_config.TextColumn("事件類型"),
                    "ticker": st.column_config.TextColumn("標的代號"),
                    "name": st.column_config.TextColumn("股票名稱"),
                    "market": st.column_config.TextColumn("市場"),
                    "shares": st.column_config.NumberColumn("股數", format="%.4g"),
                    "price": st.column_config.NumberColumn("成交單價", format="%.4f"),
                    "cash_amount": st.column_config.NumberColumn("現金金額", format="%,.2f"),
                    "fee": st.column_config.NumberColumn("手續費", format="%,.2f"),
                    "tax": st.column_config.NumberColumn("稅負", format="%,.2f"),
                    "currency": st.column_config.TextColumn("幣別"),
                    "fx_rate_to_twd": st.column_config.NumberColumn("對台幣匯率", format="%.4f"),
                    "strategy_tag": st.column_config.SelectboxColumn(
                        "策略分組 (可編輯)",
                        options=all_tag_opts,
                        default="未分類",
                        width="medium",
                        help="可直接切換此筆交易歸屬的策略分組（例如 核心被動 DCA / 主動下鞅策略）",
                    ),
                    "note": st.column_config.TextColumn("備註 (可編輯)", width="medium"),
                },
                key=f"{key_prefix}_ledger_editor_{len(events)}_{select_all_del}",
                alt=f"{ledger_label}明細表（支援線上編輯策略分組、備註與多選刪除）",
            )

            # Detect modified notes, modified strategy tags, and selected rows for deletion
            note_changes: Dict[str, Optional[str]] = {}
            tag_changes: Dict[str, Optional[str]] = {}
            selected_ids: List[str] = []
            for idx, ev in enumerate(events):
                if idx >= len(edited_df):
                    continue
                row_data = edited_df.iloc[idx]
                if bool(row_data["選取刪除"]):
                    selected_ids.append(ev.event_id)
                new_note_raw = row_data["note"]
                new_note = str(new_note_raw).strip() if pd.notna(new_note_raw) else ""
                old_note = (ev.note or "").strip()
                if new_note != old_note:
                    note_changes[ev.event_id] = new_note or None

                new_tag_raw = row_data["strategy_tag"]
                new_tag = str(new_tag_raw).strip() if pd.notna(new_tag_raw) else "未分類"
                old_tag = (ev.strategy_tag or "").strip() or "未分類"
                if new_tag != old_tag:
                    tag_changes[ev.event_id] = None if new_tag == "未分類" else new_tag

            total_meta_changes = len(set(note_changes.keys()) | set(tag_changes.keys()))
            act_c1, act_c2, act_c3 = st.columns([1.2, 1.15, 1.0])
            if act_c1.button(
                f"💾 儲存備註／分組變更 ({total_meta_changes} 筆已修改)",
                type="primary" if total_meta_changes else "secondary",
                width="stretch",
                disabled=(total_meta_changes == 0),
                key=f"{key_prefix}_save_notes_btn",
            ):
                events = update_ledger_notes(
                    note_changes,
                    ledger_path=ledger_path,
                    tag_updates=tag_changes,
                )
                st.session_state[report_state_key] = None
                st.session_state[comp_state_key] = None
                st.success(f"已更新 {total_meta_changes} 筆紀錄的備註／策略分組！")
                st.rerun()

            if act_c2.button(
                "🔄 依時序重算入金與股息股數",
                width="stretch",
                help="按真實時間軸重播全部交易：同步更新所有股息紀錄的當時持有股數，並優先扣除先前賣出與股息餘額、動態補足 DEPOSIT。",
                key=f"{key_prefix}_reconcile_dep_btn",
            ):
                try:
                    events = reconcile_and_save_auto_deposits(
                        ledger_path=ledger_path,
                        allow_margin=allow_margin,
                    )
                    st.session_state[report_state_key] = None
                    st.success("已依時間順序動態重算所有自動入金 (DEPOSIT) 與股息當時持有股數！")
                    st.rerun()
                except LedgerValidationError as exc:
                    st.error(str(exc), title="重算自動入金失敗")

            if act_c3.button(
                f"🗑️ 刪除已勾選紀錄 ({len(selected_ids)})",
                width="stretch",
                disabled=(len(selected_ids) == 0),
                key=f"{key_prefix}_del_btn",
            ):
                try:
                    events = delete_ledger_events(
                        selected_ids,
                        ledger_path=ledger_path,
                        allow_margin=allow_margin,
                    )
                    st.session_state[report_state_key] = None
                    st.success(f"已驗證並刪除 {len(selected_ids)} 筆紀錄。")
                    st.rerun()
                except LedgerValidationError as exc:
                    st.error(str(exc), title="刪除後違反帳務一致性（已中止刪除）")

    return events


def _render_portfolio_workspace(
    ledger_path: Path,
    key_prefix: str,
    state_prefix: str,
    is_paper: bool = False,
    paper_market: str = "US",
) -> None:
    """Render a self-contained historical portfolio analytics workspace for Real, US Paper, or TW Paper ledger."""
    report_state_key = f"{state_prefix}_portfolio_report"
    holdings_state_key = f"{state_prefix}_holdings_quant"
    comp_state_key = f"{state_prefix}_strategy_comparison"
    scope_state_key = f"{state_prefix}_active_scope_label"
    export_stem = (
        "tw_paper_portfolio_report"
        if (is_paper and paper_market == "TW")
        else ("paper_portfolio_report" if is_paper else "historical_portfolio_report")
    )

    if report_state_key not in st.session_state:
        st.session_state[report_state_key] = None
    if holdings_state_key not in st.session_state:
        st.session_state[holdings_state_key] = None
    if comp_state_key not in st.session_state:
        st.session_state[comp_state_key] = None
    if scope_state_key not in st.session_state:
        st.session_state[scope_state_key] = "全部合併 (整體資產)"

    if is_paper and paper_market == "TW":
        st.info(
            "此子分頁讀取獨立的台股模擬交易帳本 `data/tw_paper_ledger.json`（與真實歷史帳本及美股模擬帳本完全隔離）。"
            "每月模擬預算 NT$50,000（50% `0050.TW` 定期定額元大手續費 NT$1 vs. 50% 台股前 100 大 `C2_v13`＋`00864B.TWO` 短債停泊，"
            "採元大電子 6 折手續費、零股低消 NT$1、個股 0.3% 證交稅與開盤滑價），由 GitHub Actions `tw_paper_rebalance.yml` 自動維護。",
            title="🇹🇼 台股模擬交易投資績效追蹤（元大費率 50/50 對決）",
        )
    elif is_paper:
        st.info(
            "此子分頁讀取獨立的美股模擬交易帳本 `data/paper_ledger.json`，與您的真實歷史帳本 "
            "`data/historical_ledger.json` 完全隔離、互不干擾。系統採用完全相同的 TWR、XIRR、MDD "
            "與行為歸因引擎進行結算；可透過排程腳本 `scripts/ibkr_paper_rebalance.py` 自動同步 IBKR Paper "
            "成交紀錄，亦可在此手動新增／匯入模擬交易紀錄。",
            title="🇺🇸 美股 IBKR 模擬交易投資績效追蹤（Paper Trading）",
        )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 1.1], vertical_alignment="bottom")
        _default_bm_idx = 2 if (is_paper and paper_market == "TW") else (1 if is_paper else 0)
        bm_preset = c1.selectbox(
            "同期對照大盤基準",
            options=["VOO", "SPY", "0050.TW", "自訂代號"],
            index=_default_bm_idx,
            key=f"{key_prefix}_bm_preset",
        )
        if bm_preset == "自訂代號":
            benchmark_ticker = c2.text_input("自訂基準代號", value="QQQ", key=f"{key_prefix}_bm_custom").strip().upper()
        else:
            benchmark_ticker = bm_preset
            c2.text_input("已選基準代號", value=bm_preset, disabled=True, key=f"{key_prefix}_bm_readonly")

        as_of_dt = c3.date_input("歷史結算截止日", value=date.today(), key=f"{key_prefix}_as_of_date")
        allow_margin = c4.toggle("允許帳面負現金 (融資)", value=False, key=f"{key_prefix}_allow_margin")

    try:
        events = load_ledger(ledger_path=ledger_path)
    except Exception as exc:
        st.error(f"讀取帳本失敗：{exc}", title="帳本讀取錯誤")
        events = []

    events = _render_ledger_management_section(
        events,
        allow_margin=allow_margin,
        ledger_path=ledger_path,
        key_prefix=key_prefix,
        state_prefix=state_prefix,
        is_paper=is_paper,
    )

    # Strategy bucket filter bar (analyze All merged OR any isolated strategy tag without deleting records!)
    present_tags = list(
        dict.fromkeys(
            [(ev.strategy_tag or "").strip() or "未分類" for ev in events]
        )
    )
    scope_options = ["全部合併 (整體資產)"] + present_tags
    sc_col1, sc_col2 = st.columns([1.3, 2.0], vertical_alignment="bottom")
    selected_scope = sc_col1.selectbox(
        "🏷️ 策略分組分析範圍（免刪紀錄一鍵對比）",
        options=scope_options,
        index=0,
        help="可選擇只針對『核心被動 DCA』或『主動下鞅策略』單獨計算 TWR / XIRR / MDD；選『全部合併』時若帳本內有 2 組以上分組，會自動額外列出各分組實盤績效對決表！",
        key=f"{key_prefix}_strategy_scope_sel",
    )
    run_btn_label = "🧪 執行模擬交易績效結算與歸因" if is_paper else "📊 執行實際歷史績效結算與歸因"
    run_btn = sc_col2.button(
        run_btn_label,
        type="primary",
        width="stretch",
        disabled=(len(events) == 0),
        key=f"{key_prefix}_run_analysis_btn",
    )

    if run_btn:
        if not events:
            st.warning("請先登錄或匯入至少一筆交易紀錄。")
        else:
            with st.spinner("正在回溯歷史交易日未還原收盤價、USDTWD 匯率並重播帳本..."):
                try:
                    tag_arg = "ALL" if selected_scope == "全部合併 (整體資產)" else selected_scope
                    scoped_events = filter_events_by_strategy_tag(
                        events,
                        tag_filter=tag_arg,
                        allow_margin=allow_margin,
                    )
                    if not scoped_events:
                        st.warning(f"策略分組「{selected_scope}」目前沒有任何交易紀錄。")
                    else:
                        known_names = {ev.ticker: ev.name for ev in scoped_events if ev.ticker and ev.name}
                        report = analyze_historical_portfolio(
                            events=scoped_events,
                            benchmark_ticker=benchmark_ticker or ("SPY" if is_paper else "VOO"),
                            as_of_date=as_of_dt.isoformat(),
                            asset_names=known_names,
                            allow_margin=allow_margin,
                        )
                        st.session_state[report_state_key] = report
                        st.session_state[scope_state_key] = selected_scope
                        st.session_state[holdings_state_key] = None

                        # When analyzing ALL merged and >=2 distinct strategy tags exist, build side-by-side comparison!
                        comp_rows: List[Dict[str, object]] = []
                        if tag_arg == "ALL" and len(present_tags) >= 2:
                            for t_lbl in present_tags:
                                sub_evs = filter_events_by_strategy_tag(events, tag_filter=t_lbl, allow_margin=allow_margin)
                                if not sub_evs:
                                    continue
                                try:
                                    sub_names = {ev.ticker: ev.name for ev in sub_evs if ev.ticker and ev.name}
                                    sub_rep = analyze_historical_portfolio(
                                        events=sub_evs,
                                        benchmark_ticker=benchmark_ticker or ("SPY" if is_paper else "VOO"),
                                        as_of_date=as_of_dt.isoformat(),
                                        asset_names=sub_names,
                                        allow_margin=allow_margin,
                                    )
                                    comp_rows.append(
                                        {
                                            "策略分組": t_lbl,
                                            "紀錄筆數": len(sub_evs),
                                            "起始日": sub_rep.first_event_date,
                                            "累積淨投入 (TWD)": sub_rep.cumulative_net_principal_twd,
                                            "期末總資產 (TWD)": sub_rep.current_total_value_twd,
                                            "總淨損益 (TWD)": sub_rep.net_total_pnl_twd,
                                            "累積報酬率": sub_rep.total_return_pct,
                                            "年化 TWR": sub_rep.twr_annualized,
                                            "年化 XIRR": sub_rep.xirr_annualized if sub_rep.xirr_annualized is not None else float("nan"),
                                            "最大回撤 MDD": sub_rep.portfolio_max_drawdown,
                                        }
                                    )
                                except Exception:
                                    continue
                        st.session_state[comp_state_key] = comp_rows if len(comp_rows) >= 2 else None
                        st.success(
                            f"績效結算完成（範圍：{selected_scope}）！結算區間 `{report.first_event_date}` ～ `{report.as_of_date}`"
                            f"（共 {report.total_days} 天）。"
                        )
                except LedgerValidationError as exc:
                    st.error(str(exc), title="帳本檢核失敗")
                except Exception as exc:
                    st.error(f"結算過程發生錯誤：{exc}", title="結算失敗")

    report: Optional[HistoricalPortfolioReport] = st.session_state.get(report_state_key)
    if report is None:
        st.info(f"👆 請先在上方登錄、匯入或同步交易紀錄，再點擊 **「{run_btn_label}」**。")
        return

    active_scope_lbl = st.session_state.get(scope_state_key, "全部合併 (整體資產)")
    if active_scope_lbl != "全部合併 (整體資產)":
        st.info(f"🏷️ 目前僅顯示策略分組 **`{active_scope_lbl}`** 之獨立績效結算（原始帳本完全保留未異動）。")

    comp_rows_saved = st.session_state.get(comp_state_key)
    if comp_rows_saved:
        with st.container(border=True):
            st.markdown("##### ⚖️ 各策略分組績效一覽對決（核心被動 vs. 主動下鞅）")
            df_comp = pd.DataFrame(comp_rows_saved)
            st.dataframe(
                df_comp.style.format(
                    {
                        "累積淨投入 (TWD)": "NT${:,.0f}",
                        "期末總資產 (TWD)": "NT${:,.0f}",
                        "總淨損益 (TWD)": "NT${:+,.0f}",
                        "累積報酬率": "{:+.2%}",
                        "年化 TWR": "{:+.2%}",
                        "年化 XIRR": "{:+.2%}",
                        "最大回撤 MDD": "{:.2%}",
                    },
                    na_rep="N/A",
                ),
                width="stretch",
                hide_index=True,
                alt="各策略分組績效對決比較表",
            )

    # 0. Split / Reverse-Split Mismatch Detection Banner & One-Click Alignment
    if report.split_mismatch_alerts:
        with st.container(border=True):
            st.warning(
                f"偵測到 **{len(report.split_mismatch_alerts)}** 筆交易紀錄在登錄後發生了拆股或併股 (Reverse Split)，"
                "導致帳本內股數／單價與 yfinance 最新還原行情口徑不一致（可能造成市值或損益嚴重失真）。"
                "點擊下方按鈕即可一鍵將「股數 × 比例、單價 ÷ 比例」對齊最新口徑（總投入成本完全不變）。",
                title="⚠️ 偵測到拆股／併股口徑不一致",
            )
            df_alerts = pd.DataFrame(
                [
                    {
                        "交易日期": a.date,
                        "標的": f"{a.ticker} ({a.name})" if a.name != a.ticker else a.ticker,
                        "類型": a.event_type,
                        "帳本原股數": a.recorded_shares,
                        "帳本原單價": a.recorded_price,
                        "行情還原收盤": a.yf_close_on_date,
                        "拆併股日期": ", ".join(a.split_dates),
                        "拆併股比例": f"{a.detected_split_ratio:g}x",
                        "對齊後股數": a.suggested_shares,
                        "對齊後單價": a.suggested_price,
                    }
                    for a in report.split_mismatch_alerts
                ]
            )
            st.dataframe(
                df_alerts,
                width="stretch",
                hide_index=True,
                alt="偵測到拆股或併股口徑不一致之歷史交易紀錄與建議對齊參數",
            )
            if st.button(
                "🔧 一鍵對齊拆／併股口徑並重新結算（總投入成本不變）",
                type="primary",
                width="stretch",
                key=f"{key_prefix}_apply_split_align_btn",
            ):
                try:
                    aligned_events = apply_split_alignment(
                        report.split_mismatch_alerts,
                        ledger_path=ledger_path,
                        allow_margin=allow_margin,
                    )
                    known_names = {ev.ticker: ev.name for ev in aligned_events if ev.ticker and ev.name}
                    st.session_state[report_state_key] = analyze_historical_portfolio(
                        events=aligned_events,
                        benchmark_ticker=benchmark_ticker or ("SPY" if is_paper else "VOO"),
                        as_of_date=as_of_dt.isoformat(),
                        asset_names=known_names,
                        allow_margin=allow_margin,
                    )
                    st.success("已完成拆／併股口徑對齊並重新結算！")
                    st.rerun()
                except Exception as exc:
                    st.error(f"拆／併股對齊失敗：{exc}", title="對齊錯誤")

    # 1. Core KPI Cards
    xirr_display = f"{report.xirr_annualized:+.2%}" if report.xirr_annualized is not None else "N/A"
    timing_delta = (
        f"Timing Alpha {(report.xirr_annualized - report.twr_annualized):+.2%}"
        if report.xirr_annualized is not None
        else "現金流無法收斂"
    )
    twr_vs_bm = report.twr_annualized - report.benchmark_twr_annualized

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "目前總資產市值 (TWD)",
        f"NT${report.current_total_value_twd:,.0f}",
        f"現金餘額 NT${report.current_cash_twd:,.0f}",
        border=True,
    )
    k2.metric(
        "累積外部淨投入本金 (TWD)",
        f"NT${report.cumulative_net_principal_twd:,.0f}",
        f"期間 {report.total_days} 天 ({report.total_years:.2f} 年)",
        border=True,
    )
    k3.metric(
        "總淨損益 (TWD)",
        f"NT${report.net_total_pnl_twd:+,.0f}",
        f"總報酬率 {report.total_return_pct:+.2%}",
        border=True,
    )

    k4, k5, k6 = st.columns(3)
    k4.metric(
        "歷史年化 TWR (選股實力)",
        f"{report.twr_annualized:+.2%}",
        f"{twr_vs_bm:+.2%} vs {report.benchmark_ticker} ({report.benchmark_twr_annualized:+.2%})",
        border=True,
    )
    k5.metric(
        "歷史年化 XIRR (口袋報酬)",
        xirr_display,
        timing_delta,
        border=True,
    )
    k6.metric(
        "歷史最大回撤 (MDD) / 夏普",
        f"{report.portfolio_max_drawdown:.2%}",
        f"Sharpe {report.portfolio_sharpe:.2f}｜{report.max_drawdown_period}",
        border=True,
    )

    # 2. Behavioral Attribution Diagnosis Banner
    if report.attribution_diagnosis.startswith("✅"):
        st.success(report.attribution_diagnosis, title="TWR vs. XIRR 行為歸因診斷")
    elif report.attribution_diagnosis.startswith("⚠️"):
        st.warning(report.attribution_diagnosis, title="TWR vs. XIRR 行為歸因診斷")
    else:
        st.info(report.attribution_diagnosis, title="TWR vs. XIRR 行為歸因診斷")

    # 3. PnL Structural Breakdown
    st.markdown("#### 🧾 歷史損益結構拆解（移動平均成本法）")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("已實現價差損益 (TWD)", f"NT${report.realized_pnl_twd:+,.0f}", border=True)
    p2.metric("未實現帳面損益 (TWD)", f"NT${report.unrealized_pnl_twd:+,.0f}", border=True)
    p3.metric("累積實領股息與退稅收益 (TWD)", f"NT${report.total_dividends_twd:+,.0f}", border=True)
    p4.metric("累積交易稅費摩擦 (TWD)", f"NT${report.total_fees_and_taxes_twd:,.0f}", border=True)

    render_historical_portfolio_guide(key_prefix=f"tab3_{key_prefix}_guide")

    # 4. Interactive Charts
    ch_left, ch_right = st.columns(2)
    with ch_left:
        st.plotly_chart(
            _build_nav_comparison_fig(report),
            width="stretch",
            alt=f"投資組合歷史 TWR 單位淨值與 {report.benchmark_ticker} 基準指數對照走勢",
        )
    with ch_right:
        st.plotly_chart(
            _build_principal_vs_value_fig(report),
            width="stretch",
            alt="累積外部淨投入本金與帳戶總資產市值（新台幣）歷史成長軌跡",
        )

    st.plotly_chart(
        _build_underwater_drawdown_fig(report),
        width="stretch",
        alt=f"歷史水下回撤曲線，最大回撤 {report.portfolio_max_drawdown:.2%} 發生於 {report.max_drawdown_period}",
    )

    # 5. Annual Performance Breakdown Table
    st.markdown("#### 📅 逐年度績效對照表（Calendar Year Returns）")
    if report.annual_breakdown:
        df_annual = pd.DataFrame(
            [
                {
                    "年度": r.year,
                    "年初淨值": r.start_nav,
                    "年底淨值": r.end_nav,
                    "組合年度 TWR": r.annual_twr_pct,
                    f"基準年度報酬 ({report.benchmark_ticker})": r.benchmark_annual_pct,
                    "年度超額報酬": r.excess_return_pct,
                    "當年度淨投入 (TWD)": r.net_contribution_twd,
                    "年底總資產 (TWD)": r.year_end_value_twd,
                }
                for r in report.annual_breakdown
            ]
        )
        bm_col = f"基準年度報酬 ({report.benchmark_ticker})"
        st.dataframe(
            df_annual.style.format(
                {
                    "年初淨值": "{:.4f}",
                    "年底淨值": "{:.4f}",
                    "組合年度 TWR": "{:+.2%}",
                    bm_col: "{:+.2%}",
                    "年度超額報酬": "{:+.2%}",
                    "當年度淨投入 (TWD)": "NT${:+,.0f}",
                    "年底總資產 (TWD)": "NT${:,.0f}",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="逐年度歷史時間加權報酬率與大盤基準對照表",
        )

    # 6. Per-Asset Position & PnL Table
    st.markdown("#### 🏦 個股持倉與歷史損益明細")
    if report.asset_summaries:
        df_assets = pd.DataFrame(
            [
                {
                    "代號": a.ticker,
                    "名稱": a.name,
                    "市場": a.market,
                    "幣別": a.currency,
                    "現有股數": a.current_shares,
                    "移動平均成本": a.avg_cost_local,
                    "最新未還原收盤": a.latest_price_local,
                    "目前市值 (TWD)": a.market_value_twd,
                    "配置權重": a.weight_pct,
                    "未實現損益 (TWD)": a.unrealized_pnl_twd,
                    "未實現報酬率": a.unrealized_pnl_pct,
                    "歷史已實現損益 (TWD)": a.realized_pnl_twd,
                    "累積實領股息 (TWD)": a.total_dividends_twd,
                }
                for a in report.asset_summaries
            ]
        )
        st.dataframe(
            df_assets.style.format(
                {
                    "現有股數": "{:,.4f}",
                    "移動平均成本": "{:,.2f}",
                    "最新未還原收盤": "{:,.2f}",
                    "目前市值 (TWD)": "NT${:,.0f}",
                    "配置權重": "{:.1%}",
                    "未實現損益 (TWD)": "NT${:+,.0f}",
                    "未實現報酬率": "{:+.2%}",
                    "歷史已實現損益 (TWD)": "NT${:+,.0f}",
                    "累積實領股息 (TWD)": "NT${:+,.0f}",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="各標的現有持倉、移動平均成本、未實現損益、已實現損益與累積股息明細",
        )

    # 7. FR-H05: One-Click Submartingale Health Check on Current Holdings
    st.divider()
    st.markdown("#### 🔬 既有持倉下鞅現況體檢（串接 v2.0 Quant & Regime 引擎）")
    active_count = sum(1 for a in report.asset_summaries if a.current_shares > 1e-8)
    if st.button(
        f"🔍 一鍵檢視現有 {active_count} 檔持股之統計漂移與大盤體制狀態",
        disabled=(active_count == 0),
        width="stretch",
        key=f"{key_prefix}_check_holdings_quant_btn",
    ):
        with st.spinner("正在將現有持倉送入 v2.0 雙軌下鞅量化引擎與大盤體制濾網..."):
            q_res, reg_map, q_errs = _run_holdings_submartingale_check(report)
            st.session_state[holdings_state_key] = (q_res, reg_map, q_errs)

    holdings_check = st.session_state.get(holdings_state_key)
    if holdings_check is not None:
        q_res, reg_map, q_errs = holdings_check
        for err in q_errs:
            st.warning(err)
        if reg_map:
            reg_cols = st.columns(len(reg_map))
            for col, (mkt, rstate) in zip(reg_cols, reg_map.items()):
                col.metric(
                    f"{mkt} 大盤體制 ({rstate.benchmark_ticker})",
                    REGIME_DISPLAY_LABELS.get(rstate.regime, rstate.regime),
                    f"建議風險預算 {rstate.risk_multiplier:.0%}｜收盤相對 MA200 {rstate.close_vs_ma200_pct:+.1%}",
                    border=True,
                )
        if q_res:
            df_q = pd.DataFrame(
                [
                    {
                        "代號": q.ticker,
                        "市場": q.market,
                        "下鞅判定": "✅ 通過" if q.is_statistically_submartingale else "❌ 淘汰",
                        "量化得分": f"{q.quant_score:.1f}",
                        "年化超額對數報酬": f"{q.annualized_log_return:+.2%}",
                        "HAC p-value": f"{(q.hac_p_value if q.hac_p_value is not None else q.p_value):.4f}",
                        "多尺度 Z": f"{(q.tsm_z_score if q.tsm_z_score is not None else 0.0):+.2f}",
                        "近一年 MDD": f"{q.max_drawdown:.2%}",
                        "客觀判定摘要": q.judgment_summary,
                    }
                    for q in q_res
                ]
            )
            st.table(
                df_q,
                border="horizontal",
                width="stretch",
                hide_index=True,
                alt="現有持倉標的之 v2.0 下鞅量化檢定與大盤體制體檢結果",
            )

        render_live_screening_guide(
            title="📖 如何解讀既有持股之大盤體制、7 道量化濾網與因子公式？（點擊展開）",
            key_prefix=f"tab3_{key_prefix}_holdings_quant_guide",
        )

    # 8. FR-H06: Export Markdown & JSON Reports
    st.divider()
    md_report = generate_historical_portfolio_markdown_report(report)
    exp_c1, exp_c2 = st.columns(2)
    exp_c1.download_button(
        "📥 下載完整績效結算報告 (.md)",
        data=md_report.encode("utf-8"),
        file_name=f"{export_stem}_{report.as_of_date}.md",
        mime="text/markdown",
        width="stretch",
        key=f"{key_prefix}_dl_md_report",
    )
    exp_c2.download_button(
        "📥 下載完整績效結算數據 (.json)",
        data=report.model_dump_json(indent=2).encode("utf-8"),
        file_name=f"{export_stem}_{report.as_of_date}.json",
        mime="application/json",
        width="stretch",
        key=f"{key_prefix}_dl_json_report",
    )


def render_historical_portfolio_tab() -> None:
    """Render the standalone '📊 歷史投資績效分析' Streamlit tab with Real, US Paper & TW Paper sub-tabs."""
    st.subheader("📊 歷史投資績效分析與歸因（Historical Portfolio Analytics & Attribution）")
    st.caption(
        "針對真實交易帳本、美股 IBKR 模擬帳本與台股元大費率模擬帳本分別進行精準歷史結算：嚴格採用未還原收盤價 (Close) "
        "搭配移動平均成本法、基金淨值法 TWR 與 scipy brentq XIRR 雙軌歸因，三份帳本完全獨立互不干擾。"
    )

    sub_real, sub_us_paper, sub_tw_paper = st.tabs(
        [
            "💼 真實歷史投資績效",
            "🇺🇸 美股模擬交易（IBKR Paper）",
            "🇹🇼 台股模擬交易（50/50 0050 vs C2_v13）",
        ]
    )
    with sub_real:
        _render_portfolio_workspace(
            ledger_path=DEFAULT_LEDGER_PATH,
            key_prefix="hp",
            state_prefix="hist",
            is_paper=False,
        )
    with sub_us_paper:
        _render_portfolio_workspace(
            ledger_path=PAPER_LEDGER_PATH,
            key_prefix="paper_hp",
            state_prefix="paper_hist",
            is_paper=True,
            paper_market="US",
        )
    with sub_tw_paper:
        _render_portfolio_workspace(
            ledger_path=TW_PAPER_LEDGER_PATH,
            key_prefix="tw_paper_hp",
            state_prefix="tw_paper_hist",
            is_paper=True,
            paper_market="TW",
        )
