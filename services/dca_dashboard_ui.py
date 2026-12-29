"""Streamlit UI tab for Multi-Asset DCA Buy & Hold Benchmark & TSM Strategy Comparison."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.ui_helpers import mobile_switch

from engines.dca_benchmark import (
    DCABacktestReport,
    DCAConfig,
    generate_dca_markdown_report,
    run_dca_benchmark,
)
from engines.portfolio_tracker import compute_xirr
from engines.strict_walk_forward_backtest import WalkForwardReport
from models.schemas import MarketType
from services.raw_dividend_fetcher import fetch_raw_portfolio_histories


def _parse_allocation_text(raw_text: str) -> Dict[str, float]:
    """Parse lines like '0050.TW: 0.6' or 'SPY=0.7' into allocation dict."""
    alloc: Dict[str, float] = {}
    for line in raw_text.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned:
            continue
        sep = ":" if ":" in cleaned else ("=" if "=" in cleaned else ",")
        if sep not in cleaned:
            raise ValueError(f"格式錯誤：`{cleaned}`，請使用 `代號: 權重`（例如 `0050.TW: 0.6`）。")
        sym, w_str = cleaned.split(sep, 1)
        sym = sym.strip().upper()
        w = float(w_str.strip())
        alloc[sym] = w
    return alloc


def _build_dca_principal_vs_value_fig(report: DCABacktestReport) -> go.Figure:
    """Plot Cumulative Principal vs Total Portfolio Value over time."""
    df = report.to_equity_dataframe()
    fig = go.Figure()
    if df.empty:
        return fig

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Cumulative_Principal"],
            mode="lines",
            name="累積外部投入總本金 (含手續費)",
            line=dict(color="#576574", width=2.0, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Total_Portfolio_Value"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(16, 172, 132, 0.16)",
            name="最終總資產價值 (持股 + 現金 + 應收息)",
            line=dict(color="#10ac84", width=2.6),
        )
    )
    fig.update_layout(
        title="定期定額 (DCA) 累積投入本金 vs. 總資產成長曲線",
        xaxis_title="交易日期",
        yaxis_title="金額",
        hovermode="x unified",
        template="plotly_white",
        height=420,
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


def _compute_fair_dca_vs_wf_dollar_comparison(
    dca_report: DCABacktestReport,
    wf_report: WalkForwardReport,
) -> Optional[Dict[str, object]]:
    """Simulate identical monthly DCA cash flows into BOTH DCA TWRR NAV and Walk-Forward NAV.

    Uses the exact external cash-flow dates & amounts from `dca_report.transactions` within the
    overlapping window so both strategies receive identical deposits on identical dates, enabling
    a 100% fair final total-asset & XIRR showdown.
    """
    df_dca = dca_report.to_equity_dataframe()
    if df_dca.empty or not wf_report.equity_curve:
        return None
    df_wf = pd.DataFrame([p.model_dump() for p in wf_report.equity_curve])
    if df_wf.empty:
        return None

    common_start = max(str(df_dca["Date"].iloc[0]), str(df_wf["date"].iloc[0]))
    common_end = min(str(df_dca["Date"].iloc[-1]), str(df_wf["date"].iloc[-1]))
    if common_start >= common_end:
        return None

    # Aggregate identical external monthly cash flows within [common_start, common_end]
    flows_by_date: Dict[str, float] = {}
    for tx in dca_report.transactions:
        if common_start <= tx.date <= common_end and tx.external_principal_added > 0.0:
            flows_by_date[tx.date] = flows_by_date.get(tx.date, 0.0) + float(tx.external_principal_added)
    if not flows_by_date:
        return None

    # Build forward-filled NAV series on the union of dates
    s_dca = pd.Series(
        df_dca["TWRR_Index"].astype(float).values,
        index=df_dca["Date"].astype(str).values,
    )
    s_wf = pd.Series(
        df_wf["strategy_equity"].astype(float).values,
        index=df_wf["date"].astype(str).values,
    )
    all_dates = sorted(set(s_dca.index).union(s_wf.index).union(flows_by_date.keys()))
    all_dates = [d for d in all_dates if common_start <= d <= common_end]
    if not all_dates:
        return None

    s_dca_ff = s_dca.reindex(all_dates).ffill().bfill()
    s_wf_ff = s_wf.reindex(all_dates).ffill().bfill()

    dca_units = 0.0
    wf_units = 0.0
    cum_principal = 0.0
    xirr_flows_dca: List[tuple[str, float]] = []
    xirr_flows_wf: List[tuple[str, float]] = []

    for d in all_dates:
        amt = flows_by_date.get(d, 0.0)
        if amt > 0.0:
            nav_d = float(s_dca_ff.loc[d])
            nav_w = float(s_wf_ff.loc[d])
            if nav_d > 0.0 and nav_w > 0.0:
                dca_units += amt / nav_d
                wf_units += amt / nav_w
                cum_principal += amt
                xirr_flows_dca.append((d, -amt))
                xirr_flows_wf.append((d, -amt))

    if cum_principal <= 0.0:
        return None

    end_date = all_dates[-1]
    dca_final = dca_units * float(s_dca_ff.loc[end_date])
    wf_final = wf_units * float(s_wf_ff.loc[end_date])

    dca_xirr = compute_xirr([*xirr_flows_dca, (end_date, dca_final)])
    wf_xirr = compute_xirr([*xirr_flows_wf, (end_date, wf_final)])

    return {
        "start_date": common_start,
        "end_date": end_date,
        "deposit_count": len(xirr_flows_dca),
        "total_principal": cum_principal,
        "dca_final": dca_final,
        "dca_profit": dca_final - cum_principal,
        "dca_roi": (dca_final - cum_principal) / cum_principal,
        "dca_xirr": dca_xirr,
        "wf_final": wf_final,
        "wf_profit": wf_final - cum_principal,
        "wf_roi": (wf_final - cum_principal) / cum_principal,
        "wf_xirr": wf_xirr,
        "diff_wf_minus_dca": wf_final - dca_final,
        "diff_pct": (wf_final - dca_final) / dca_final if dca_final > 0.0 else 0.0,
    }


def _build_dca_vs_tsm_twrr_fig(
    dca_report: DCABacktestReport,
    wf_report: Optional[WalkForwardReport] = None,
    wf_tickers: Optional[List[str]] = None,
) -> go.Figure:
    """Plot DCA TWRR index (normalized to 1.0), optionally overlaid with active TSM Walk-Forward equity."""
    df_dca = dca_report.to_equity_dataframe()
    fig = go.Figure()
    if df_dca.empty:
        return fig

    if wf_report is not None and wf_report.equity_curve:
        df_wf = pd.DataFrame([p.model_dump() for p in wf_report.equity_curve])
        # Align overlapping window & re-base BOTH curves to 1.0 at overlap start
        common_start = max(df_dca["Date"].iloc[0], df_wf["date"].iloc[0])
        df_dca_sub = df_dca[df_dca["Date"] >= common_start].copy()
        df_wf_sub = df_wf[df_wf["date"] >= common_start].copy()
        if not df_dca_sub.empty and not df_wf_sub.empty:
            base_dca = float(df_dca_sub["TWRR_Index"].iloc[0])
            base_wf = float(df_wf_sub["strategy_equity"].iloc[0])
            if base_dca > 0.0 and base_wf > 0.0:
                df_dca_sub["rebased"] = df_dca_sub["TWRR_Index"] / base_dca
                df_wf_sub["rebased"] = df_wf_sub["strategy_equity"] / base_wf
                fig.add_trace(
                    go.Scatter(
                        x=df_dca_sub["Date"],
                        y=df_dca_sub["rebased"],
                        mode="lines",
                        name="DCA 被動基準 TWRR 淨值 (含真實股息再投入)",
                        line=dict(color="#2e86de", width=2.4),
                    )
                )
                ticker_tag = ""
                if wf_tickers:
                    shown = ", ".join(wf_tickers[:4])
                    suffix = f" 等 {len(wf_tickers)} 檔" if len(wf_tickers) > 4 else ""
                    ticker_tag = f": {shown}{suffix}"
                fig.add_trace(
                    go.Scatter(
                        x=df_wf_sub["date"],
                        y=df_wf_sub["rebased"],
                        mode="lines",
                        name=f"嚴格雙軌主動策略・時間序列動能 ({wf_report.market}/{wf_report.asset_mode}{ticker_tag})",
                        line=dict(color="#ee5253", width=2.2),
                    )
                )

    if not fig.data:
        fig.add_trace(
            go.Scatter(
                x=df_dca["Date"],
                y=df_dca["TWRR_Index"],
                mode="lines",
                name="DCA 被動基準 TWRR 淨值 (含真實股息再投入)",
                line=dict(color="#2e86de", width=2.4),
            )
        )

    fig.update_layout(
        title="時間加權淨值曲線 (TWRR) — 同起點 (=1.0) 對比基準與主動策略",
        xaxis_title="交易日期",
        yaxis_title="淨值倍數 (初始 = 1.0)",
        hovermode="x unified",
        template="plotly_white",
        height=340,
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


def render_dca_benchmark_tab() -> None:
    """Render the standalone Multi-Asset DCA Buy & Hold Benchmark backtest tab."""
    st.subheader("💰 多標的定期定額 (DCA) Buy & Hold 歷史基準回測")
    st.caption(
        "嚴格採用未還原市場價格 ＋ 獨立歷史股息/拆股事件（非 Adj Close 近似），"
        "精確計算買入手續費計入本金、假日順延、零股控制、發放日延遲真實 DRIP 與 XIRR / TWRR。"
    )

    if "dca_report" not in st.session_state:
        st.session_state["dca_report"] = None

    with st.container(border=True):
        preset = st.segmented_control(
            "快速預設投資組合",
            options=["台股 ETF (0050 60% + 0056 40%)", "美股 ETF (SPY 70% + QQQ 30%)"],
            default="台股 ETF (0050 60% + 0056 40%)",
            key="dca_preset",
        )
        is_tw = (preset or "").startswith("台股")
        default_market: MarketType = "TW" if is_tw else "US"
        default_alloc_str = "0050.TW: 0.6\n0056.TW: 0.4" if is_tw else "SPY: 0.7\nQQQ: 0.3"
        default_contrib = 10000.0 if is_tw else 500.0
        default_fee_rate = 0.001425 if is_tw else 0.0
        default_min_fee = 1.0 if is_tw else 0.0
        default_div_tax = 0.0 if is_tw else 0.30
        default_delay = 21 if is_tw else 14

        c1, c2, c3 = st.columns([2, 1, 1])
        alloc_text = c1.text_area(
            "投資組合與權重（每行 `代號: 權重`，總和須為 1.0）",
            value=default_alloc_str,
            height=90,
            key=f"dca_alloc_{preset}",
        )
        today_dt = date.today()
        start_dt = c2.date_input(
            "回測起始日",
            value=today_dt - timedelta(days=365 * 5),
            key="dca_start_date",
        )
        end_dt = c2.date_input(
            "回測結束日",
            value=today_dt,
            key="dca_end_date",
        )
        monthly_contrib = c3.number_input(
            "每月固定投入總預算",
            min_value=100.0,
            value=default_contrib,
            step=1000.0 if is_tw else 100.0,
            key=f"dca_contrib_{preset}",
        )
        invest_day = c3.number_input(
            "每月固定扣款日 (1~31)",
            min_value=1,
            max_value=31,
            value=10,
            step=1,
            key="dca_invest_day",
        )

        f1, f2, f3, f4 = st.columns(4)
        fee_rate = f1.number_input(
            "買入手續費率",
            min_value=0.0,
            max_value=0.05,
            value=default_fee_rate,
            step=0.0001,
            format="%.6f",
            key=f"dca_fee_rate_{preset}",
        )
        fee_discount = f2.number_input(
            "手續費折數 (1.0=無折)",
            min_value=0.05,
            max_value=1.0,
            value=0.6 if is_tw else 1.0,
            step=0.05,
            key=f"dca_fee_disc_{preset}",
        )
        min_fee = f3.number_input(
            "單筆最低手續費",
            min_value=0.0,
            value=default_min_fee,
            step=1.0,
            key=f"dca_min_fee_{preset}",
        )
        div_tax = f4.number_input(
            "股息預扣稅率",
            min_value=0.0,
            max_value=0.50,
            value=default_div_tax,
            step=0.05,
            key=f"dca_div_tax_{preset}",
        )

        o1, o2, o3, o4 = st.columns(4)
        fee_mode_choice = o1.segmented_control(
            "手續費扣款口徑",
            options=["inclusive", "exclusive"],
            default="inclusive",
            help="inclusive: 預算內扣費 (固定扣款額含費); exclusive: 預算外加費",
            key="dca_fee_mode",
        )
        allow_frac = mobile_switch("允許零股/碎股交易", value=True, key="dca_allow_frac", container=o2)
        reinvest_imm = mobile_switch("發放日立即股息再投入", value=True, key="dca_reinvest_imm", container=o3)
        pay_delay = o4.number_input(
            "股息發放延遲 (交易日)",
            min_value=0,
            max_value=60,
            value=default_delay,
            step=1,
            key=f"dca_pay_delay_{preset}",
        )

        run_dca_btn = st.button(
            "執行定期定額 (DCA) 歷史基準回測",
            type="primary",
            width="stretch",
            key="dca_run_btn",
        )

    if run_dca_btn:
        try:
            alloc = _parse_allocation_text(alloc_text)
            cfg = DCAConfig(
                start_date=start_dt.isoformat(),
                end_date=end_dt.isoformat(),
                market=default_market,
                allocation=alloc,
                monthly_contribution=float(monthly_contrib),
                investment_day=int(invest_day),
                buy_fee_rate=float(fee_rate),
                fee_discount=float(fee_discount),
                min_fee=float(min_fee),
                fee_mode=fee_mode_choice or "inclusive",  # type: ignore[arg-type]
                allow_fractional=allow_frac,
                dividend_tax_rate=float(div_tax),
                dividend_pay_delay_days=int(pay_delay),
                reinvest_immediately=reinvest_imm,
            )
            with st.spinner("下載未還原市場價格與獨立歷史股息/拆股事件，執行逐日帳務模擬..."):
                histories = fetch_raw_portfolio_histories(
                    allocation=cfg.allocation,
                    market=cfg.market,
                    start_date=cfg.start_date,
                    end_date=cfg.end_date,
                )
                report = run_dca_benchmark(histories=histories, config=cfg)
            st.session_state["dca_report"] = report
            st.success(f"回測完成！共執行 {report.summary.dca_executions} 次定期定額扣款、記錄 {len(report.dividend_events)} 筆除息事件。")
        except Exception as exc:
            st.error(f"DCA 回測執行失敗：{exc}")

    report: Optional[DCABacktestReport] = st.session_state.get("dca_report")
    if report is None:
        st.info("請設定投資組合與每月投入規則，點擊上方按鈕產出嚴格的 DCA 基準報表。")
        return

    s = report.summary
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("累積外部投入本金 (含費)", f"{s.total_invested_capital:,.0f}", f"純股本 {s.net_stock_cost:,.0f}")
    k2.metric("最終總資產價值", f"{s.final_portfolio_value:,.0f}", f"淨損益 {s.net_profit:+,.0f}")
    k3.metric("總報酬率 (Total ROI)", f"{s.total_roi_pct:+.2%}", f"扣款 {s.dca_executions} 次")
    k4.metric("內部報酬率 (XIRR)", f"{s.xirr:+.2%}", "資金加權年化")
    k5.metric("時間加權 (TWRR 年化)", f"{s.twrr_annualized:+.2%}", f"累積 {s.twrr_total:+.1%}")
    k6.metric("MDD / 夏普比率", f"{s.max_drawdown:.2%}", f"Sharpe {s.sharpe_ratio:.2f}")

    st.caption(
        f"累積淨現金股息：`{s.total_dividends_net:,.2f}`（已再投入 `{s.total_drip_reinvested:,.2f}`，不計入外部本金）｜"
        f"總買入手續費：`{s.total_fees_paid:,.2f}`（外部 `{s.total_external_fees:,.2f}` ＋ 股息再投入 `{s.total_drip_fees:,.2f}`）｜"
        f"期末剩餘現金：`{s.ending_cash_balance:,.2f}`（外部零頭 `{s.ending_external_idle_cash:,.2f}` ＋ 股息零頭 `{s.ending_dividend_cash:,.2f}`）"
    )

    st.plotly_chart(_build_dca_principal_vs_value_fig(report), width="stretch")

    wf_rep: Optional[WalkForwardReport] = st.session_state.get("strict_wf_report")
    wf_tickers: Optional[List[str]] = st.session_state.get("strict_wf_tickers")
    wf_seq: int = int(st.session_state.get("strict_wf_run_seq", 0))
    if wf_rep is not None and wf_rep.equity_curve:
        wf_pool_desc = ", ".join(wf_tickers) if wf_tickers else f"共 {wf_rep.universe_size} 檔"
        st.caption(
            f"🔴 目前疊加之主動策略來源（嚴格雙軌 Walk-Forward・時間序列動能策略第 #{wf_seq} 次結果，非台積電 TSM）："
            f"`{wf_rep.market} / {wf_rep.asset_mode}`｜標的池：`{wf_pool_desc}`｜"
            f"期間：`{wf_rep.full_metrics.start_date} ~ {wf_rep.full_metrics.end_date}`｜"
            f"策略淨年化：`{wf_rep.full_metrics.net_cagr:+.2%}`"
        )
        if wf_rep.market != report.config.market:
            st.warning(
                f"注意：目前 DCA 為 `{report.config.market}` 市場，但疊加的嚴格雙軌主動策略是 `{wf_rep.market}` 市場；"
                "若要公平對比，請先到「🛡️ 嚴格雙軌 Walk-Forward」改跑同一市場與標的池。"
            )
    else:
        st.info(
            "💡 **尚未疊加主動策略對照曲線**：請先前往 **「🛡️ 嚴格雙軌 Walk-Forward 驗證報表」** 執行一次同市場之回測，"
            "切回本頁就會自動疊加紅線對比 TWRR 淨值，並顯示下方「⚖️ 相同每月定期定額資金・最終總資產公平對決」！"
        )
    st.plotly_chart(
        _build_dca_vs_tsm_twrr_fig(report, wf_rep, wf_tickers=wf_tickers),
        width="stretch",
        key=f"dca_vs_tsm_twrr_{wf_seq}_{report.config.start_date}_{report.config.end_date}_{s.dca_executions}",
        alt="DCA 被動基準 TWRR 淨值與嚴格雙軌主動策略同起點對照走勢圖",
    )

    # Fair apples-to-apples monthly DCA cash-flow showdown
    if wf_rep is not None and wf_rep.equity_curve:
        fair = _compute_fair_dca_vs_wf_dollar_comparison(report, wf_rep)
        if fair is not None:
            st.markdown("#### ⚖️ 相同每月定期定額資金・最終總資產公平對決")
            st.caption(
                f"公平對照規則：在共同重疊區間 `{fair['start_date']} ~ {fair['end_date']}` 內，"
                f"於**完全相同的日期投入完全相同的每期金額**（共 `{fair['deposit_count']}` 期，累積本金 `{fair['total_principal']:,.0f}`），"
                "分別依 DCA 單位淨值與嚴格雙軌主動策略單位淨值（已內含真實摩擦成本與 Tab 2 所選之閒置資金 SGOV 停泊設定）換算期末總資產與 XIRR。"
            )
            raw_dv = fair["diff_wf_minus_dca"]
            raw_dp = fair["diff_pct"]
            diff_val = float(raw_dv) if isinstance(raw_dv, (int, float)) else 0.0
            diff_pct = float(raw_dp) if isinstance(raw_dp, (int, float)) else 0.0
            if diff_val > 0.0:
                st.success(
                    f"🏆 **嚴格雙軌主動策略勝出！** 投入相同定期定額本金，最終總資產多出 **`+{diff_val:,.0f}`（`{diff_pct:+.2%}`）**。",
                    title="相同資金定期定額・最終總資產勝負",
                )
            elif diff_val < 0.0:
                st.info(
                    f"🏆 **DCA 被動定期定額勝出！** 投入相同定期定額本金，DCA 最終總資產多出 **`+{abs(diff_val):,.0f}`（`{abs(diff_pct):.2%}`）**。",
                    title="相同資金定期定額・最終總資產勝負",
                )
            else:
                st.info("⚖️ 兩者最終總資產完全平手。")

            fc1, fc2, fc3 = st.columns(3)
            fc1.metric(
                "相同累積投入總本金",
                f"{fair['total_principal']:,.0f}",
                f"共 {fair['deposit_count']} 期相同日期扣款",
                border=True,
            )
            fc2.metric(
                "DCA 被動基準・最終總資產",
                f"{fair['dca_final']:,.0f}",
                f"淨損益 {fair['dca_profit']:+,.0f} ({fair['dca_roi']:+.1%})｜XIRR {fair['dca_xirr']:+.2%}",
                border=True,
            )
            fc3.metric(
                "嚴格雙軌主動策略・最終總資產",
                f"{fair['wf_final']:,.0f}",
                f"淨損益 {fair['wf_profit']:+,.0f} ({fair['wf_roi']:+.1%})｜XIRR {fair['wf_xirr']:+.2%}",
                border=True,
            )

    # Asset summary breakdown
    st.markdown("#### 1️⃣ 各標的期末持股與帳務明細")
    asset_df = pd.DataFrame(
        [
            {
                "代號": a.ticker,
                "目標權重": a.target_weight,
                "期末股數": a.ending_shares,
                "期末未還原價": a.ending_price,
                "期末市值": a.ending_market_value,
                "外部投入本金(含費)": a.external_principal_invested,
                "純淨股票成本": a.net_stock_cost,
                "總手續費": a.total_fees_paid,
                "實領淨股息": a.net_dividends_received,
                "股息再投入": a.drip_reinvested_amount,
                "剩餘零頭現金": a.ending_idle_cash,
            }
            for a in report.asset_summaries
        ]
    )
    st.dataframe(
        asset_df.style.format(
            {
                "目標權重": "{:.0%}",
                "期末股數": "{:,.4f}",
                "期末未還原價": "{:,.2f}",
                "期末市值": "{:,.2f}",
                "外部投入本金(含費)": "{:,.2f}",
                "純淨股票成本": "{:,.2f}",
                "總手續費": "{:,.2f}",
                "實領淨股息": "{:,.2f}",
                "股息再投入": "{:,.2f}",
                "剩餘零頭現金": "{:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    if report.dividend_events:
        with st.expander(f"檢視歷史除息與發放事件明細（共 {len(report.dividend_events)} 筆）", expanded=False):
            div_df = pd.DataFrame(
                [
                    {
                        "代號": e.ticker,
                        "除息日": e.ex_date,
                        "發放日": e.pay_date,
                        "除息基準股數": e.shares_at_ex_date,
                        "每股現金股息": e.dividend_per_share,
                        "稅前股息總額": e.gross_amount,
                        "預扣稅額": e.tax_amount,
                        "實領淨股息": e.net_amount,
                        "已於回測期間發放": "✅ 是" if e.is_paid_within_window else "⏳ 否",
                    }
                    for e in report.dividend_events
                ]
            )
            st.dataframe(
                div_df.style.format(
                    {
                        "除息基準股數": "{:,.4f}",
                        "每股現金股息": "{:,.4f}",
                        "稅前股息總額": "{:,.2f}",
                        "預扣稅額": "{:,.2f}",
                        "實領淨股息": "{:,.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="DCA 回測歷史除息、預扣稅與發放日明細表",
            )

    if report.transactions:
        with st.expander(f"檢視全部 DCA 與 DRIP 成交明細（共 {len(report.transactions)} 筆）", expanded=False):
            tx_df = pd.DataFrame(
                [
                    {
                        "成交日期": t.date,
                        "交易類型": t.event_type,
                        "代號": t.ticker,
                        "成交未還原價": t.price,
                        "買入股數": t.shares_bought,
                        "純淨股票成本": t.stock_cost,
                        "手續費": t.fee,
                        "總投入支出": t.total_outflow,
                        "新增外部本金": t.external_principal_added,
                        "動用股息現金": t.dividend_cash_used,
                        "備註": t.note,
                    }
                    for t in report.transactions
                ]
            )
            st.dataframe(
                tx_df.style.format(
                    {
                        "成交未還原價": "{:,.2f}",
                        "買入股數": "{:,.4f}",
                        "純淨股票成本": "{:,.2f}",
                        "手續費": "{:,.2f}",
                        "總投入支出": "{:,.2f}",
                        "新增外部本金": "{:,.2f}",
                        "動用股息現金": "{:,.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="DCA 定期定額與 DRIP 股息再投入全部成交明細表",
            )

    if report.schedule_logs:
        with st.expander(f"檢視假日順延與扣款排程日誌（共 {len(report.schedule_logs)} 筆）", expanded=False):
            for lg in report.schedule_logs:
                st.markdown(f"- {lg}")

    md_text = generate_dca_markdown_report(report)
    eq_csv = report.to_equity_dataframe().drop(columns=["Holdings_Detail"]).to_csv(index=False).encode("utf-8-sig")
    with st.container(border=True):
        d1, d2, d3 = st.columns([2, 1, 1], vertical_alignment="center")
        d1.markdown("**完整 DCA 帳務報表與每日淨值曲線匯出**")
        d2.download_button(
            label="下載 Markdown 報表 (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"dca_benchmark_{report.config.market}_{report.summary.end_date}.md",
            mime="text/markdown",
            width="stretch",
            key="dl_dca_md",
        )
        d3.download_button(
            label="下載每日淨值曲線 (.csv)",
            data=eq_csv,
            file_name=f"dca_equity_curve_{report.config.market}_{report.summary.end_date}.csv",
            mime="text/csv",
            width="stretch",
            key="dl_dca_csv",
        )
        with st.expander("展開閱讀完整 Markdown 報表", expanded=False):
            st.markdown(md_text)
