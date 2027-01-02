"""Streamlit UI components for Strict Dual-Track Walk-Forward Verification & Objective Reports."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import BASE_DIR, settings
from engines.portfolio_diagnostics import (
    BootstrapStressReport,
    DiversificationDiagnostics,
    ParameterPlateauReport,
    compute_diversification_diagnostics,
    compute_idle_capital_allocation,
    estimate_dsr_from_summary,
    run_block_bootstrap_stress_test,
    run_parameter_plateau_check,
)
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, MarketRegimeState
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    WalkForwardReport,
    generate_markdown_report,
    run_strict_walk_forward_backtest,
)
from engines.top100_discovery import load_latest_discovery_report, run_full_top100_discovery
from models.schemas import AssetModeType, FinalStockReport, MarketType, QuantCheckResult, StockRawBundle
from services.cache import load_cached_bundle, save_cached_bundle
from services.fx_fetcher import get_fx_rate_to_twd
from services.metrics_guide_ui import render_walk_forward_guide
from services.pipeline import load_watchlist_file, parse_watchlist_text
from services.report_formatter import generate_live_screening_markdown_report
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock
from services.watchlist_sync import DAILY_WATCHLIST_PATH, update_daily_watchlist

PRESET_WATCHLISTS: Dict[str, tuple[MarketType, AssetModeType, Path]] = {
    "US 跨資產 ETF (軌道 A)": ("US", "ETF", BASE_DIR / "configs" / "us_etf_watchlist.txt"),
    "TW 核心 ETF (軌道 A)": ("TW", "ETF", BASE_DIR / "configs" / "tw_etf_watchlist.txt"),
    "US 反倖存者平衡個股 (軌道 B)": ("US", "STOCK", BASE_DIR / "configs" / "us_balanced_watchlist.txt"),
    "TW 反倖存者平衡個股 (軌道 B)": ("TW", "STOCK", BASE_DIR / "configs" / "tw_balanced_watchlist.txt"),
    "US 前 100 大上市股 (軌道 B)": ("US", "STOCK", BASE_DIR / "configs" / "us_top100_watchlist.txt"),
    "TW 前 100 大上市股 (軌道 B)": ("TW", "STOCK", BASE_DIR / "configs" / "tw_top100_watchlist.txt"),
}

REGIME_DISPLAY_LABELS: Dict[str, str] = {
    "BULL": "BULL (多頭擴張)",
    "SIDEWAYS": "SIDEWAYS (盤整警戒)",
    "BEAR": "BEAR (空頭防禦)",
}


def _slice_bundle_to_lookback(bundle: StockRawBundle, requested_start_str: str) -> StockRawBundle:
    """Slice bundle prices to dates >= requested_start_str so shorter backtests match the slider."""
    sliced = [p for p in bundle.prices if p.date >= requested_start_str]
    if len(sliced) >= 60:
        return bundle.model_copy(update={"prices": sliced})
    return bundle


def _load_or_fetch_history(
    ticker: str,
    market: MarketType,
    lookback_days: int,
    cache_dir: Path,
) -> Optional[StockRawBundle]:
    """Load cached multi-year history if it covers the requested lookback, otherwise fetch fresh.

    Also slices the returned bundle to the requested lookback window so decreasing the
    slider (e.g. 8 -> 3 years) accurately narrows the backtest period while keeping the
    longer history cached for future runs.
    """
    requested_start = date.today() - timedelta(days=lookback_days)
    requested_start_str = requested_start.isoformat()
    # Allow up to 20 calendar days of holiday/weekend slack at the start of the window
    coverage_cutoff_str = (requested_start + timedelta(days=20)).isoformat()

    cached = load_cached_bundle(ticker, cache_dir=cache_dir)
    if cached is not None and len(cached.prices) >= 250 and cached.prices[0].date <= coverage_cutoff_str:
        return _slice_bundle_to_lookback(cached, requested_start_str)

    fetcher = fetch_tw_stock if market == "TW" else fetch_us_stock
    try:
        bundle = fetcher(
            ticker=ticker,
            lookback_days=lookback_days,
            fetch_news=False,
            use_cache=False,
            cache_dir=cache_dir,
        )
        # Keep whichever series spans further back in the cache
        if cached is None or len(bundle.prices) >= len(cached.prices):
            save_cached_bundle(bundle, cache_dir=cache_dir)
        return _slice_bundle_to_lookback(bundle, requested_start_str)
    except Exception:
        if cached is not None and len(cached.prices) >= 60:
            return _slice_bundle_to_lookback(cached, requested_start_str)
        return None


def _build_wf_equity_figure(report: WalkForwardReport) -> go.Figure:
    """Plot Strategy Net vs Gross vs Benchmark cumulative equity curve with regime shading."""
    df = pd.DataFrame([p.model_dump() for p in report.equity_curve])
    fig = go.Figure()
    if df.empty:
        return fig

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["strategy_equity"],
            mode="lines",
            name="策略淨值 (扣稅費滑價)",
            line=dict(color="#10ac84", width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["gross_equity"],
            mode="lines",
            name="策略毛淨值 (未扣摩擦)",
            line=dict(color="#10ac84", width=1.4, dash="dot"),
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["benchmark_equity"],
            mode="lines",
            name=f"基準 Buy & Hold ({report.benchmark_ticker})",
            line=dict(color="#576574", width=2.0, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"嚴格日曆時間 Walk-Forward 淨值曲線 ({report.market} / {report.asset_mode})",
        xaxis_title="交易日期",
        yaxis_title="累積淨值 (初始 = 1.0)",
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


def _build_wf_exposure_figure(report: WalkForwardReport) -> go.Figure:
    """Plot dynamic portfolio exposure scaled by volatility targeting and market regime."""
    df = pd.DataFrame([p.model_dump() for p in report.equity_curve])
    fig = go.Figure()
    if df.empty:
        return fig

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["exposure"] * 100.0,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(46, 134, 222, 0.18)",
            line=dict(color="#2e86de", width=1.8),
            name="動態總曝險比例 (%)",
        )
    )
    fig.update_layout(
        title="波動率縮放 ＋ 大盤體制動態曝險變化 (%)",
        xaxis_title="交易日期",
        yaxis_title="總投入倉位 (%)",
        yaxis=dict(range=[0, 105]),
        hovermode="x unified",
        template="plotly_white",
        height=260,
    )
    return fig


def _build_correlation_heatmap_figure(diag: DiversificationDiagnostics) -> go.Figure:
    """Plot pairwise return correlation matrix heatmap for the evaluated universe."""
    fig = go.Figure()
    tickers = diag.tickers
    if not tickers or not diag.corr_matrix:
        return fig
    z_mat = [[diag.corr_matrix.get(r, {}).get(c, 0.0) for c in tickers] for r in tickers]
    text_mat = [[f"{val:.2f}" for val in row] for row in z_mat]
    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=tickers,
            y=tickers,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu_r",
            text=text_mat if len(tickers) <= 15 else None,
            texttemplate="%{text}" if len(tickers) <= 15 else None,
            hovertemplate="%{y} ↔ %{x}<br>相關係數: %{z:.3f}<extra></extra>",
            colorbar=dict(title="相關係數"),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"標的池日報酬相關係數矩陣（近 {diag.aligned_days} 日）",
            font=dict(size=14),
        ),
        template="plotly_white",
        height=390,
        margin=dict(l=45, r=16, t=72, b=45),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _build_bootstrap_mdd_figure(boot: BootstrapStressReport) -> go.Figure:
    """Plot histogram of block-bootstrap simulated MDD with observed & 95% worst-case lines."""
    fig = go.Figure()
    if not boot.simulated_mdds:
        return fig
    mdd_pcts = [x * 100.0 for x in boot.simulated_mdds]
    fig.add_trace(
        go.Histogram(
            x=mdd_pcts,
            nbinsx=35,
            marker_color="rgba(238, 82, 83, 0.65)",
            name="模擬 MDD 分布 (%)",
        )
    )
    fig.add_vline(
        x=boot.observed_mdd * 100.0,
        line_width=2.4,
        line_dash="dash",
        line_color="#2e86de",
    )
    fig.add_vline(
        x=boot.boot_mdd_p95 * 100.0,
        line_width=2.4,
        line_dash="solid",
        line_color="#c0392b",
    )
    # Legend-only proxy traces for the vertical reference lines (zero overlap on any mobile screen!)
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"歷史實測 MDD ({boot.observed_mdd:.1%})",
            line=dict(color="#2e86de", width=2.4, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"95% 最壞情境 MDD ({boot.boot_mdd_p95:.1%})",
            line=dict(color="#c0392b", width=2.4, dash="solid"),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Block Bootstrap MDD 分布（{boot.n_simulations:,} 次 × {boot.block_size} 日）",
            font=dict(size=14),
        ),
        xaxis_title="最大回撤 (%)",
        yaxis_title="模擬路徑次數",
        template="plotly_white",
        height=410,
        margin=dict(t=64, b=120, l=48, r=16),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.30,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_plateau_heatmap_figure(plateau: ParameterPlateauReport) -> go.Figure:
    """Plot 3x3 Sharpe Ratio parameter plateau heatmap."""
    fig = go.Figure()
    if not plateau.cells:
        return fig
    cell_map = {(c.holding_days, c.significance_level): c for c in plateau.cells}
    h_labels = [f"H={h}日" for h in plateau.holding_grid]
    a_labels = [f"α={a:.3f}" for a in plateau.alpha_grid]
    z_mat = []
    text_mat = []
    for a in plateau.alpha_grid:
        z_row = []
        t_row = []
        for h in plateau.holding_grid:
            c = cell_map.get((h, a))
            if c is None:
                z_row.append(0.0)
                t_row.append("—")
            else:
                star = " ★" if c.is_base else ""
                z_row.append(c.sharpe)
                t_row.append(f"夏普 {c.sharpe:.2f}{star}<br>OOS {c.oos_cagr:+.1%}")
        z_mat.append(z_row)
        text_mat.append(t_row)

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=h_labels,
            y=a_labels,
            colorscale="YlGn",
            text=text_mat,
            texttemplate="%{text}",
            hovertemplate="持有期 %{x}｜顯著水準 %{y}<br>策略夏普: %{z:.2f}<extra></extra>",
            colorbar=dict(title="策略夏普"),
        )
    )
    fig.update_layout(
        title="3×3 參數高原敏感度熱力圖（★ 為目前基準設定）",
        xaxis_title="單梯次持有期 (holding_days)",
        yaxis_title="統計顯著水準 (α)",
        template="plotly_white",
        height=320,
    )
    return fig


def _read_ledger_idle_and_sweep_twd(
    market: str,
    ledger_source: str,
    fx_rate_usd_to_twd: float,
) -> tuple[float, float, int]:
    """Read-only fast replay of Tab 3 ledger to extract deployable cash (TWD) and short-bond sweep value (TWD)."""
    from services.portfolio_store import (
        DEFAULT_LEDGER_PATH,
        PAPER_LEDGER_PATH,
        load_ledger,
        sort_ledger_events,
    )

    path = PAPER_LEDGER_PATH if ledger_source == "paper" else DEFAULT_LEDGER_PATH
    if not path.exists():
        return 0.0, 0.0, 0
    try:
        all_events = sort_ledger_events(load_ledger(path))
    except Exception:
        return 0.0, 0.0, 0
    # Strictly isolate "主動下鞅策略" events so DCA / legacy long-term holdings never leak in
    events = [ev for ev in all_events if (ev.strategy_tag or "").strip() == "主動下鞅策略"]
    if not events:
        return 0.0, 0.0, 0

    sweep_prefixes = ("00864B",) if market == "TW" else ("SGOV",)
    cash_twd = 0.0
    sweep_shares = 0.0
    sweep_last_px_local = 0.0
    sweep_ticker_found: Optional[str] = None

    for ev in events:
        fx_ev = float(ev.fx_rate_to_twd) if ev.fx_rate_to_twd and ev.fx_rate_to_twd > 0.0 else (
            1.0 if ev.currency == "TWD" else fx_rate_usd_to_twd
        )
        t_up = (ev.ticker or "").strip().upper()
        is_sweep = any(t_up.startswith(pref) for pref in sweep_prefixes)
        if ev.event_type == "DEPOSIT":
            cash_twd += float(ev.cash_amount) * fx_ev
        elif ev.event_type == "WITHDRAW":
            cash_twd -= float(ev.cash_amount) * fx_ev
        elif ev.event_type == "INCOME":
            cash_twd += (float(ev.cash_amount) - float(ev.fee) - float(ev.tax)) * fx_ev
        elif ev.event_type == "DIVIDEND":
            gross = float(ev.cash_amount) if float(ev.cash_amount) > 0.0 else float(ev.shares) * float(ev.price)
            cash_twd += (gross - float(ev.fee) - float(ev.tax)) * fx_ev
        elif ev.event_type == "BUY":
            cash_twd -= (float(ev.shares) * float(ev.price) + float(ev.fee) + float(ev.tax)) * fx_ev
            if is_sweep:
                sweep_shares += float(ev.shares)
                if float(ev.price) > 0.0:
                    sweep_last_px_local = float(ev.price)
                sweep_ticker_found = t_up
        elif ev.event_type == "SELL":
            cash_twd += (float(ev.shares) * float(ev.price) - float(ev.fee) - float(ev.tax)) * fx_ev
            if is_sweep:
                sweep_shares = max(0.0, sweep_shares - float(ev.shares))
                if float(ev.price) > 0.0:
                    sweep_last_px_local = float(ev.price)
                sweep_ticker_found = t_up
        elif ev.event_type == "STOCK_SPLIT" and is_sweep and float(ev.shares) > 0.0:
            sweep_shares *= float(ev.shares)
            if sweep_last_px_local > 0.0:
                sweep_last_px_local /= float(ev.shares)

    sweep_val_twd = 0.0
    if sweep_shares > 1e-6:
        latest_px = sweep_last_px_local
        lookup_sym = sweep_ticker_found or ("00864B.TWO" if market == "TW" else "SGOV")
        for cdir in (settings.CACHE_DIR / "strict_wf_history", settings.CACHE_DIR):
            b = load_cached_bundle(lookup_sym, cache_dir=cdir)
            if b is not None and b.prices:
                latest_px = float(b.prices[-1].close)
                break
        if latest_px > 0.0:
            sweep_fx = 1.0 if market == "TW" else fx_rate_usd_to_twd
            sweep_val_twd = sweep_shares * latest_px * sweep_fx

    return max(0.0, round(cash_twd, 0)), max(0.0, round(sweep_val_twd, 0)), len(events)


def _render_idle_capital_allocator(
    quant_results: List[QuantCheckResult],
    reports: List[FinalStockReport],
    market: str,
    regime_state: Optional[MarketRegimeState] = None,
) -> None:
    """Interactive calculator: 3-bucket capital pool (fresh + rollover + prior sweep) & net sweep guidance."""
    passed_any = [q for q in quant_results if q.is_statistically_submartingale]
    is_tw = market == "TW"
    sweep_etf_lbl = "00864B" if is_tw else "SGOV"

    with st.container(border=True):
        st.markdown("#### 💰 當期主動資金池與短債調度自動試算")
        if regime_state is not None and regime_state.regime == "BEAR":
            st.warning(
                f"目前大盤處於 **BEAR（空頭防禦）**，主動買股風險預算為 `0%`，建議暫不新開倉，並將帳上閒置現金全額停泊於短債 **`{sweep_etf_lbl}`** 避險領息。",
                title="空頭防禦停泊短債",
            )
            return
        if not passed_any:
            st.info("今日觀察清單尚無通過 7 大關的標的，本期建議保留 100% 閒置資金待機。")
            return

        fx_rate = 1.0
        if not is_tw:
            try:
                fx_rate = float(get_fx_rate_to_twd("USD", date.today().isoformat()))
                if fx_rate <= 0.0:
                    fx_rate = 32.0
            except Exception:
                fx_rate = 32.0

        fresh_key = f"live_fresh_capital_twd_{market}"
        roll_key = f"live_rollover_cash_twd_{market}"
        sweep_key = f"live_prior_sweep_twd_{market}"
        src_key = f"live_ledger_src_{market}"
        msg_key = f"live_ledger_sync_msg_{market}"

        if fresh_key not in st.session_state:
            st.session_state[fresh_key] = 25_000.0
        if roll_key not in st.session_state:
            st.session_state[roll_key] = 0.0
        if sweep_key not in st.session_state:
            st.session_state[sweep_key] = 0.0

        def _on_sync_from_ledger() -> None:
            chosen_src = str(st.session_state.get(src_key, "real"))
            c_twd, s_twd, n_ev = _read_ledger_idle_and_sweep_twd(market, chosen_src, fx_rate)
            st.session_state[roll_key] = float(c_twd)
            st.session_state[sweep_key] = float(s_twd)
            src_lbl = "模擬帳本" if chosen_src == "paper" else "真實帳本"
            if n_ev == 0:
                st.session_state[msg_key] = (
                    f"ℹ️ {src_lbl} 目前無標記為 `主動下鞅策略` 的交易紀錄（已隔離排除其他策略，帶入 NT$0）。"
                )
            else:
                st.session_state[msg_key] = (
                    f"✅ 已唯讀同步 {src_lbl}【僅限 `主動下鞅策略` 共 {n_ev} 筆事件】：帳上現金結餘 **NT${c_twd:,.0f}**、"
                    f"現有 `{sweep_etf_lbl}` 短債市值 **NT${s_twd:,.0f}**（已排除 DCA 與既有長期部位，可再手動微調）。"
                )

        # Row 0: Ledger one-click read-only sync & allocation mode
        top_c1, top_c2, top_c3 = st.columns([1.05, 1.05, 1.7], vertical_alignment="bottom")
        top_c1.selectbox(
            "帳本唯讀帶入來源",
            options=["real", "paper"],
            format_func=lambda x: "📘 真實帳本 (Tab 3)" if x == "real" else "🧪 模擬帳本 (Paper)",
            key=src_key,
        )
        top_c2.button(
            "🔄 一鍵帶入帳本現金與短債",
            width="stretch",
            on_click=_on_sync_from_ledger,
            help="純唯讀計算帳本中【僅限「主動下鞅策略」標籤】之未投入現金（含賣股已實現獲利與股息）以及現有短債持倉市值，嚴格排除核心被動 DCA 與既有長期部位，絕不修改帳本檔案。",
            key=f"live_sync_ledger_btn_{market}",
        )
        mode_choice = top_c3.segmented_control(
            "資金分配模式",
            options=["vol_target", "full_invest"],
            default="vol_target",
            format_func=lambda m: (
                "依系統建議權重（餘額停泊/留現）" if m == "vol_target" else "100% 等比滿額分配至過關股"
            ),
            key=f"live_alloc_mode_{market}",
        )
        eff_mode = mode_choice or "vol_target"

        if st.session_state.get(msg_key):
            st.caption(str(st.session_state[msg_key]))

        # Row 1: 3-bucket transparent capital pool
        cap_c1, cap_c2, cap_c3 = st.columns(3)
        fresh_twd = cap_c1.number_input(
            "① 本期新投入預算 (TWD)",
            min_value=0.0,
            step=5_000.0,
            format="%.0f",
            key=fresh_key,
            help="本期新發薪或新撥入主動策略的增量預算。",
        )
        rollover_twd = cap_c2.number_input(
            "② 前期結餘＋已實現回收 (TWD)",
            min_value=0.0,
            step=1_000.0,
            format="%.0f",
            key=roll_key,
            help="前期未投入現金、到期賣股回收本金與已實現獲利、股息。",
        )
        prior_sweep_twd = cap_c3.number_input(
            f"③ 前期停泊短債額度 ({sweep_etf_lbl} TWD)",
            min_value=0.0,
            step=1_000.0,
            format="%.0f",
            key=sweep_key,
            help=f"前期已停泊在 {sweep_etf_lbl} 短債、本期買股若現金不足時可隨時賣出調度的市值。",
        )

        hand_cash_twd = float(fresh_twd) + float(rollover_twd)
        idle_cap_twd = hand_cash_twd + float(prior_sweep_twd)
        effective_cap = idle_cap_twd if is_tw else round(idle_cap_twd / fx_rate, 2)
        hand_cash_eff = hand_cash_twd if is_tw else round(hand_cash_twd / fx_rate, 2)
        prior_sweep_eff = float(prior_sweep_twd) if is_tw else round(float(prior_sweep_twd) / fx_rate, 2)

        if is_tw:
            st.caption(
                f"💼 **本期總可調度主動資金：`NT${idle_cap_twd:,.0f}`**"
                f"（手邊現金 `NT${hand_cash_twd:,.0f}` ＋ 可調度 `{sweep_etf_lbl}` 短債 `NT${prior_sweep_twd:,.0f}`）"
            )
        else:
            st.caption(
                f"💼 **本期總可調度主動資金：`NT${idle_cap_twd:,.0f}` ≈ `US${effective_cap:,.2f}`**"
                f"（匯率 `1 USD ≈ {fx_rate:.2f} TWD`｜手邊現金 `US${hand_cash_eff:,.2f}` ＋ 可調度 `SGOV` `US${prior_sweep_eff:,.2f}`）"
            )

        # Read Tab 1 top-panel 0-quota deterministic Composite Score setting (single source of truth)
        use_live_comp = bool(st.session_state.get("live_use_composite_gate_top", True))
        live_comp_th = float(st.session_state.get("live_composite_th_top", 65.0))

        # Resolve ticker names and latest close prices from reports & local cache (zero network delay)
        name_map: Dict[str, str] = {r.ticker: r.name for r in reports if getattr(r, "name", "")}
        price_map: Dict[str, float] = {}
        bundle_map: Dict[str, Any] = {}
        for q in passed_any:
            for cdir in (settings.CACHE_DIR, settings.CACHE_DIR / "strict_wf_history"):
                b = load_cached_bundle(q.ticker, cache_dir=cdir)
                if b is not None and b.prices:
                    if q.ticker not in name_map and b.name:
                        name_map[q.ticker] = b.name
                    price_map[q.ticker] = float(b.prices[-1].close)
                    bundle_map[q.ticker] = b
                    break

        comp_score_map: Dict[str, float] = {}
        effective_quant_results = list(quant_results)
        if use_live_comp:
            from services.fundamental_fetcher import (
                compute_deterministic_composite_score,
                fetch_point_in_time_fundamentals,
            )

            today_iso = date.today().isoformat()
            filtered_qr = []
            filtered_out_labels: List[str] = []
            for q in quant_results:
                if q.is_statistically_submartingale:
                    b_obj = bundle_map.get(q.ticker)
                    pit_f = getattr(b_obj, "fundamentals", None) if b_obj is not None else None
                    if pit_f is None:
                        try:
                            pit_f = fetch_point_in_time_fundamentals(
                                ticker=q.ticker,
                                market=("TW" if is_tw else "US"),
                                eval_date=today_iso,
                                prices_df=(b_obj.prices if b_obj is not None else None),
                            )
                        except Exception:
                            pit_f = None
                    c_res = compute_deterministic_composite_score(
                        quant_score=q.quant_score,
                        fundamentals=pit_f,
                        threshold=float(live_comp_th),
                    )
                    comp_score_map[q.ticker] = c_res.composite_score
                    if not c_res.passed_threshold:
                        filtered_out_labels.append(f"{q.ticker} ({c_res.composite_score:.1f})")
                        q = q.model_copy(update={"is_statistically_submartingale": False, "target_vol_weight": 0.0})
                filtered_qr.append(q)
            effective_quant_results = filtered_qr
            if filtered_out_labels:
                st.caption(
                    f"🛡️ 0 額度綜合分數門檻（`>= {live_comp_th:.0f}`，無 AI）已剔除未達標標的：{', '.join(filtered_out_labels)}"
                )

        budget_cap = regime_state.risk_multiplier if regime_state is not None else 1.0
        plan = compute_idle_capital_allocation(
            quant_results=effective_quant_results,
            total_capital=effective_cap,
            market=market,
            mode=eff_mode,
            name_map=name_map,
            price_map=price_map,
            risk_multiplier=budget_cap,
        )

        if not plan.rows:
            st.info("過關標的目前建議權重為 0%，暫無須投入資金。")
            return

        fmt_money = (lambda v: f"NT${v:,.0f}") if is_tw else (lambda v: f"US${v:,.2f}")
        m1, m2, m3 = st.columns(3)
        alloc_twd_eq = round(plan.total_allocated_amount * fx_rate, 0)
        rem_twd_eq = round(plan.remaining_cash * fx_rate, 0)
        m1.metric(
            "本期預計總投入金額",
            fmt_money(plan.total_allocated_amount),
            f"投入比例 {plan.total_allocated_weight:.1%}" + ("" if is_tw else f"（約 NT${alloc_twd_eq:,.0f}）"),
            delta_color="off",
        )
        use_live_cash_sweep = bool(st.session_state.get("live_idle_cash_sweep_top", True))
        min_sweep_cash = 1000.0 if is_tw else 20.0
        can_sweep_now = (
            use_live_cash_sweep
            and plan.remaining_cash >= min_sweep_cash
            and (len(plan.rows) >= 2 or (regime_state is not None and regime_state.regime == "BEAR"))
        )
        cash_shortfall = max(0.0, plan.total_allocated_amount - hand_cash_eff)
        cash_surplus = max(0.0, hand_cash_eff - plan.total_allocated_amount)
        need_sell_sweep = min(prior_sweep_eff, cash_shortfall)

        m2.metric(
            "保留現金（未投入餘額）" if not can_sweep_now else f"停泊後短債目標總額 ({sweep_etf_lbl})",
            fmt_money(plan.remaining_cash),
            f"佔總池 {plan.remaining_cash_pct:.1%}"
            + (
                f"（停泊 {sweep_etf_lbl} 短債）"
                if (is_tw and can_sweep_now)
                else (
                    ""
                    if is_tw
                    else (
                        f"（約 NT${rem_twd_eq:,.0f}，停泊 SGOV）"
                        if can_sweep_now
                        else f"（約 NT${rem_twd_eq:,.0f}，保留現金）"
                    )
                )
            ),
            delta_color="off",
        )
        m3.metric(
            "預計買進檔數",
            f"{len(plan.rows)} 檔",
            "依波動率反比權重自動分配",
            delta_color="off",
        )

        # Actionable net short-bond sweep / unsweep guidance
        if need_sell_sweep > 1e-6:
            remain_sweep_after = max(0.0, prior_sweep_eff - need_sell_sweep)
            st.warning(
                f"📤 **短債贖回調度指引（賣出 `{sweep_etf_lbl}` 補齊買股資金）**："
                f"本期預計買股 **{fmt_money(plan.total_allocated_amount)}**，超過手邊現金 **{fmt_money(hand_cash_eff)}**；"
                f"建議先**賣出 {fmt_money(need_sell_sweep)} 的 `{sweep_etf_lbl}`** 調度買股（賣出後剩餘 `{sweep_etf_lbl}` 停泊額度 **{fmt_money(remain_sweep_after)}**）。"
            )
        elif can_sweep_now and cash_surplus >= min_sweep_cash:
            total_sweep_after = prior_sweep_eff + cash_surplus
            prior_note = f"（連同前期 `{sweep_etf_lbl}` {fmt_money(prior_sweep_eff)}，停泊總額將達 **{fmt_money(total_sweep_after)}**）" if prior_sweep_eff > 1e-6 else ""
            etf_desc = (
                "中信美國公債 0-1 年，台版 SGOV，不配息累積淨值、免證交稅免換匯"
                if is_tw
                else "0～3 個月美國短天期國庫券 ETF，月配息"
            )
            st.success(
                f"📥 **短債加碼停泊建議（已達 {len(plan.rows)} 檔）**：買股後手邊尚餘現金 **{fmt_money(cash_surplus)}**，"
                f"建議加碼停泊於 **`{sweep_etf_lbl}`（{etf_desc}）**{prior_note}；下期主動策略需買股時隨時賣出調度。"
            )
        elif use_live_cash_sweep and cash_surplus > 1e-6 and len(plan.rows) < 2:
            prior_note = f"（前期 `{sweep_etf_lbl}` {fmt_money(prior_sweep_eff)} 維持續抱）" if prior_sweep_eff > 1e-6 else ""
            st.info(
                f"💵 **暫留現金待機**：買股後手邊尚餘現金 **{fmt_money(cash_surplus)}**，因目前僅買進 `{len(plan.rows)}` 檔（未達 2 檔且非空頭），"
                f"建議暫留現金等待期內新達標標的，避免短線進出短債多付價差{prior_note}。"
            )

        alloc_rows = []
        for row in plan.rows:
            if row.estimated_shares is None:
                shares_str = "—"
            elif is_tw:
                lots = row.estimated_shares / 1000.0
                shares_str = f"{int(row.estimated_shares):,} 股 ({lots:.2f} 張)"
            else:
                shares_str = f"{row.estimated_shares:,.4f} 股"
            item_dict: Dict[str, Any] = {
                "代號": row.ticker,
                "名稱": row.name,
                "量化分": row.quant_score,
            }
            if use_live_comp:
                item_dict["綜合分數"] = comp_score_map.get(row.ticker, row.quant_score)
            item_dict["EWMA 波動"] = row.ewma_volatility
            item_dict["分配權重"] = row.applied_weight
            item_dict[f"建議投入金額 ({plan.currency_symbol})"] = row.allocated_amount
            if not is_tw:
                item_dict["約合台幣 (NT$)"] = round(row.allocated_amount * fx_rate, 0)
            item_dict["參考最新收盤價"] = row.latest_close if row.latest_close is not None else float("nan")
            item_dict["預估可買股數（零股/碎股）"] = shares_str
            alloc_rows.append(item_dict)

        amt_col = f"建議投入金額 ({plan.currency_symbol})"
        fmt_dict: Dict[Any, Any] = {
            "量化分": "{:.1f}",
            "EWMA 波動": "{:.1%}",
            "分配權重": "{:.1%}",
            amt_col: "{:,.0f}" if is_tw else "{:,.2f}",
            "參考最新收盤價": "{:,.2f}",
        }
        if use_live_comp:
            fmt_dict["綜合分數"] = "{:.1f}"
        if not is_tw:
            fmt_dict["約合台幣 (NT$)"] = "{:,.0f}"
        st.dataframe(
            pd.DataFrame(alloc_rows).style.format(fmt_dict, na_rep="—"),
            width="stretch",
            hide_index=True,
            alt="依當期閒置資金與波動率建議權重自動計算的逐檔投入金額與預估可買股數表",
        )
        st.caption(
            "💡 金額即時試算不重跑掃描；實際下單請依券商開盤即時報價與零股／碎股規則微調（尚未扣除手續費）。"
        )


def render_live_detailed_analysis_report(
    quant_results: List[QuantCheckResult],
    reports: List[FinalStockReport],
    market: str,
    asset_mode: AssetModeType = "STOCK",
    regime_state: Optional[MarketRegimeState] = None,
) -> None:
    """Render an objective, comprehensive live screening analysis report directly on-page."""
    if not quant_results:
        return

    st.divider()
    st.subheader("📑 詳細量化分析結果與逐檔客觀判定報表")

    if regime_state is not None:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.8, 1.0, 1.0, 1.0])
            c1.metric(
                "大盤體制 (Regime)",
                REGIME_DISPLAY_LABELS.get(regime_state.regime, regime_state.regime),
                f"風險預算 {regime_state.risk_multiplier:.0%}",
            )
            c2.metric(f"{regime_state.benchmark_ticker} 相對 MA200", f"{regime_state.close_vs_ma200_pct:+.1%}")
            c3.metric("12M 超額動能", f"{regime_state.excess_mom_12m:+.1%}")
            c4.metric("近 20 日年化波動", f"{regime_state.vol_20d_ann:.1%}")
            st.caption(f"體制判定依據：{regime_state.explanation}")

    rows = []
    for q in quant_results:
        rows.append(
            {
                "代號": q.ticker,
                "模式": q.asset_mode,
                "判定": "✅ 通過" if q.is_statistically_submartingale else "❌ 淘汰",
                "量化分": q.quant_score,
                "年化對數報酬": q.annualized_log_return,
                "EWMA 波動": q.ewma_volatility if q.ewma_volatility is not None else q.annualized_volatility,
                "HAC t 值": q.hac_t_statistic if q.hac_t_statistic is not None else q.t_statistic,
                "HAC p-value": q.hac_p_value if q.hac_p_value is not None else q.p_value,
                "FDR q-value": q.fdr_q_value if q.fdr_q_value is not None else float("nan"),
                "多尺度 Z": q.tsm_z_score if q.tsm_z_score is not None else float("nan"),
                "趨勢 R²": q.trend_r_squared if q.trend_r_squared is not None else float("nan"),
                "下行波動比": q.downside_vol_spike_ratio if q.downside_vol_spike_ratio is not None else float("nan"),
                "最大回撤": q.max_drawdown,
                "建議權重": q.target_vol_weight if q.target_vol_weight is not None else 0.0,
                "客觀判定說明": q.judgment_summary or "；".join(q.rejection_reasons) or "通過嚴格量化檢定",
            }
        )

    df_full = pd.DataFrame(rows)
    pass_cnt = sum(1 for q in quant_results if q.is_statistically_submartingale)
    fail_cnt = len(quant_results) - pass_cnt

    def _style_judgment_col(val: object) -> str:
        text = str(val or "")
        if text.startswith("✅") or ("通過" in text and "未通過" not in text):
            return "background-color: #d4edda; color: #155724;"
        return "background-color: #f8d7da; color: #721c24;"

    styled_full = (
        df_full.style.map(_style_judgment_col, subset=["客觀判定說明"])
        .format(
            {
                "量化分": "{:.1f}",
                "年化對數報酬": "{:+.1%}",
                "EWMA 波動": "{:.1%}",
                "HAC t 值": "{:.2f}",
                "HAC p-value": "{:.4f}",
                "FDR q-value": "{:.4f}",
                "多尺度 Z": "{:+.2f}",
                "趨勢 R²": "{:+.2f}",
                "下行波動比": "{:.2f}x",
                "最大回撤": "{:.1%}",
                "建議權重": "{:.1%}",
            },
            na_rep="—",
        )
    )
    with st.expander(
        f"展開檢視「逐檔詳細量化分析與客觀判定明細」（共 {len(rows)} 檔｜✅ 通過 {pass_cnt} 檔 / ❌ 淘汰 {fail_cnt} 檔）",
        expanded=True,
    ):
        st.dataframe(
            styled_full,
            width="stretch",
            hide_index=True,
            height=440,
            column_config={
                "客觀判定說明": st.column_config.TextColumn("客觀判定說明", width="large"),
            },
            alt="全體觀察名單雙軌量化檢定明細與客觀判定說明（可滾動與點欄排序）",
        )

    # --- Live Idle Capital Allocation Calculator ---
    _render_idle_capital_allocator(
        quant_results=quant_results,
        reports=reports,
        market=market,
        regime_state=regime_state,
    )

    md_report = generate_live_screening_markdown_report(
        quant_results=quant_results,
        final_reports=reports,
        market=market,
        asset_mode=asset_mode,
        regime_state=regime_state,
    )

    with st.container(border=True):
        col_dl1, col_dl2 = st.columns([3, 1], vertical_alignment="center")
        col_dl1.markdown("**完整客觀文字報表（含體制診斷、全指標明細與逐檔判定理由）**")
        col_dl2.download_button(
            label="下載分析報表 (.md)",
            data=md_report.encode("utf-8"),
            file_name=f"quant_analysis_report_{market}_{asset_mode}_{date.today().isoformat()}.md",
            mime="text/markdown",
            width="stretch",
            key="dl_live_md_report",
        )
        with st.expander("展開閱讀完整 Markdown 分析報表", expanded=False):
            st.markdown(md_report)


def render_strict_walk_forward_tab() -> None:
    """Render the dedicated Anti-Cheat Dual-Track Walk-Forward Verification & Report tab."""
    st.subheader("🛡️ 嚴格雙軌 Walk-Forward 防作弊驗證與統計報表")
    st.caption(
        "零前視偏差（T0 收盤訊號 → T+1 開盤成交）、真實稅費與滑價、台股漲跌停鎖死順延、"
        "無重疊日曆時間梯次組合（Jegadeesh-Titman / MOP 2012），含 IS/OOS 切分與市場體制穩定度拆解。"
    )

    if "strict_wf_report" not in st.session_state:
        st.session_state["strict_wf_report"] = None

    # Handle one-click injection from the Top-100 discovery panel BEFORE widgets instantiate
    pending_apply = st.session_state.pop("_wf_apply_discovery", None)
    if isinstance(pending_apply, dict):
        p_key = pending_apply.get("preset_key")
        p_text = pending_apply.get("tickers_text")
        if p_key in PRESET_WATCHLISTS and isinstance(p_text, str) and p_text.strip():
            st.session_state["wf_preset_choice"] = p_key
            st.session_state[f"wf_tickers_{p_key}"] = p_text.strip()
            st.toast(f"已帶入組合至「{p_key}」，可直接點擊上方藍色按鈕執行驗證！", icon="📥")

    with st.container(border=True):
        preset_choice = st.segmented_control(
            "選擇驗證軌道與預設標的池",
            options=list(PRESET_WATCHLISTS.keys()),
            default="US 跨資產 ETF (軌道 A)",
            help="軌道 A（ETF 模式）：動能不跳月（3M/6M/12M），台股賣出證交稅 0.1%。軌道 B（個股 STOCK 模式）：動能跳過近 1 個月（6-1M/12-1M）防短線反轉，台股賣出證交稅 0.3%。",
            key="wf_preset_choice",
        )
        preset_key = preset_choice or "US 跨資產 ETF (軌道 A)"
        wf_market, wf_mode, preset_path = PRESET_WATCHLISTS[preset_key]
        default_tickers = (
            ", ".join(load_watchlist_file(preset_path))
            if preset_path.exists()
            else ("SPY, QQQ, IWM, TLT, GLD" if wf_market == "US" else "0050, 0056, 00679B")
        )

        col_t1, col_t2 = st.columns([2, 1])
        wf_tickers_text = col_t1.text_area(
            "驗證標的池（可自行增減，建議包含弱勢股以避免倖存者偏差）",
            value=default_tickers,
            height=90,
            key=f"wf_tickers_{preset_key}",
        )
        with col_t2:
            eval_years = st.slider(
                "實際評估回測年數（自動往前多抓 1 年暖機期）",
                min_value=2,
                max_value=8,
                value=5,
                step=1,
                help="例如選 5 年時，系統會自動抓取近 6 年歷史資料（前 1 年作為量化指標暖機期、完整評估最近 5 年），以便與 DCA 5 年回測完整對齊。",
                key="wf_hist_years",
            )
            holding_days = st.segmented_control(
                "單梯次持有期 (交易日)",
                options=[21, 63, 126],
                default=21,
                key="wf_holding_days",
            )
            holding_days_val = int(holding_days or 21)

        # 1. Clean 3x2 grid of boolean toggles (grouped by Wind-control / Gate / Execution)
        t_col1, t_col2, t_col3 = st.columns(3)
        with t_col1:
            use_regime = st.toggle("啟用大盤體制濾網", value=True, key="wf_use_regime")
            use_liq = st.toggle("啟用流動性濾網 (ADV)", value=True, key="wf_use_liq")
        with t_col2:
            use_fdr = st.toggle("啟用 BH-FDR 多重檢定校正", value=False, key="wf_use_fdr")
            use_wf_comp_gate = st.toggle(
                "📊 啟用綜合分數門檻",
                value=True,
                help="量化 50% + 基本面 P1/P3/P4 50%，完全無 AI 干涉！以 Point-in-Time 財報造血 (P1)、估值安全邊際 (P3) 與 200日線乖離 (P4) 搭配量化分數計算『綜合分數』。",
                key="wf_use_composite_gate",
            )
        with t_col3:
            use_wf_daily_staggered = st.toggle(
                "📅 啟用期內每日分批進場",
                value=True,
                help="開啟時模擬實戰每日掃描（解法二）：每 21 交易日週期內每日檢視未買標的，達標即依單檔上限與剩餘預算分批進場並實抱滿 H 日；關閉則僅於每期 T0 單日進場。",
                key="wf_daily_staggered_entry",
            )
            use_wf_cash_sweep = st.toggle(
                "💵 閒置現金停泊短債",
                value=True,
                help="開啟時當主動持股 >= 2 檔或大盤進入 BEAR 空頭避險時，自動將未投入之閒置資金暫泊於短債 ETF（美股 SGOV / 台股 00864B）並扣 0.05% 調度滑價；下期需買股時隨時賣出調度。",
                key="wf_idle_cash_sweep",
            )

        # 2. Clean 3-column row of numeric inputs (uniform height & alignment)
        n_col1, n_col2, n_col3 = st.columns(3)
        alpha_val = n_col1.number_input(
            "統計顯著水準 α",
            min_value=0.01,
            max_value=0.20,
            value=0.10,
            step=0.01,
            help="容忍『誤判純靠運氣為真趨勢』的最大誤報機率上限（C2_v13 預設 0.10 = 90% 信心水準，大幅降低空手率並提升 OOS 夏普）。同時控制：① 選股進場門檻 (hac_p < α、BH-FDR fdr_q < α)；② 回測頂部統計判決門檻。",
            key="wf_alpha",
        )
        max_single_weight_pct = n_col2.number_input(
            "單檔權重上限 (%)",
            min_value=5,
            max_value=100,
            value=25,
            step=5,
            help="預設 25%（對齊實戰單檔風控上限與期內分批配置）；多檔同日過關且加總超過當期大盤體制預算時仍會自動縮放",
            key="wf_max_single_weight_pct_v2",
        )
        wf_comp_th = n_col3.number_input(
            "綜合分數門檻",
            min_value=50.0,
            max_value=90.0,
            value=65.0,
            step=5.0,
            disabled=(not use_wf_comp_gate),
            key="wf_composite_threshold",
        )

        from services.rf_rate_provider import get_latest_rf_info
        _rf_us, _rf_us_src, _rf_us_dt = get_latest_rf_info("US", allow_network=False)
        _rf_tw, _rf_tw_src, _rf_tw_dt = get_latest_rf_info("TW", allow_network=False)
        st.caption(
            f"📌 現行引擎規格（`C2_v13`）：Point-in-Time 動態無風險利率 $R_f$（美股 **{_rf_us:.2%}** [{_rf_us_src} {_rf_us_dt}] ｜ "
            f"台股 **{_rf_tw:.3%}** [{_rf_tw_src} {_rf_tw_dt}]）｜"
            f"第 5 關波動度標準化回撤 `|MDD| / EWMA波動 <= 1.25x` ｜ 目標年化波動 `13%` ｜ 預設持有期 `21` 交易日"
        )

        cur_daily = load_watchlist_file(DAILY_WATCHLIST_PATH) if DAILY_WATCHLIST_PATH.exists() else []

        c_act1, c_act2, c_act3 = st.columns([1.8, 1.15, 1.25], vertical_alignment="center")
        run_wf_btn = c_act1.button(
            "執行防作弊 Walk-Forward 統計驗證",
            type="primary",
            width="stretch",
            key="wf_run_btn",
        )
        load_daily_btn = c_act2.button(
            "📂 載入每日觀察名單",
            width="stretch",
            disabled=not bool(cur_daily),
            help="一鍵將目前 configs/daily_watchlist.txt 的每日自動掃描名單載入驗證標的池（並自動切換至對應美股／台股軌道），方便定期健檢是否仍為綠燈。",
            key="wf_load_daily_watchlist_btn",
        )
        save_daily_btn = c_act3.button(
            "⭐ 覆蓋為每日觀察名單",
            width="stretch",
            help="將目前上方輸入框內的標的清單直接覆蓋至 configs/daily_watchlist.txt；若已設定 GITHUB_TOKEN 也會自動同步至 GitHub，供隔天 08:45 自動掃描使用。",
            key="wf_save_daily_watchlist_btn",
        )

        if cur_daily:
            st.caption(f"📌 目前每日自動掃描觀察名單（共 {len(cur_daily)} 檔）：`{', '.join(cur_daily)}`")

    if load_daily_btn and cur_daily:
        is_tw_pool = all(
            t.upper().endswith((".TW", ".TWO")) or t.isdigit()
            for t in cur_daily
        )
        target_preset = (
            "TW 反倖存者平衡個股 (軌道 B)" if is_tw_pool else "US 反倖存者平衡個股 (軌道 B)"
        )
        st.session_state["_wf_apply_discovery"] = {
            "preset_key": target_preset,
            "tickers_text": ", ".join(cur_daily),
        }
        st.rerun()

    if save_daily_btn:
        parsed_daily = parse_watchlist_text(wf_tickers_text)
        if not parsed_daily:
            st.warning("驗證標的池為空，無法覆蓋每日觀察名單。")
        else:
            gh_token = os.getenv("GITHUB_TOKEN", "").strip()
            if not gh_token:
                try:
                    gh_token = str(st.secrets.get("GITHUB_TOKEN", "")).strip()
                except Exception:
                    gh_token = ""
            try:
                sync_res = update_daily_watchlist(
                    tickers=parsed_daily,
                    market=wf_market,
                    source_note=f"嚴格雙軌頁面一鍵覆蓋 ({preset_key})",
                    github_token=gh_token,
                )
                joined = ", ".join(sync_res["tickers"])
                if sync_res["github_synced"]:
                    commit_link = sync_res.get("commit_url")
                    link_md = f"（[查看 GitHub Commit]({commit_link})）" if commit_link else ""
                    st.success(
                        f"✅ 已覆蓋每日自動掃描觀察名單（共 {len(sync_res['tickers'])} 檔：`{joined}`）並成功同步至 GitHub！{link_md} "
                        "下一個交易日 09:00 自動掃描將直接套用此清單。"
                    )
                elif not sync_res["has_token"]:
                    if _is_cloud_environment():
                        st.warning(
                            f"⚠️ 已暫時更新本頁名單（`{joined}`），但因為尚未在 Streamlit Cloud Secrets 設定 `GITHUB_TOKEN`，"
                            "尚未自動推送回 GitHub Repo（隔天 09:00 排程仍會讀 GitHub 上的舊名單）。\n\n"
                            "👉 若要啟用雲端一鍵同步：請在 GitHub 建立僅限本 Repo `Contents: Read and write` 的 Fine-Grained Token，"
                            "貼到 Streamlit Cloud `Manage app → Settings → Secrets` 新增一行 `GITHUB_TOKEN = \"github_pat_...\"` 即可永久生效！"
                        )
                    else:
                        st.success(
                            f"✅ 已覆蓋本機 `configs/daily_watchlist.txt`（共 {len(sync_res['tickers'])} 檔：`{joined}`）！"
                            "若要讓雲端 09:00 GitHub Actions 同步生效，請 `git push` 或於 `.env` 設定 `GITHUB_TOKEN` 以啟用自動推送。"
                        )
                else:
                    st.warning(
                        f"⚠️ 已覆蓋本機觀察名單（`{joined}`），但同步至 GitHub 時發生錯誤：{sync_res.get('github_error')}"
                    )
            except Exception as exc:
                st.error(f"覆蓋每日觀察名單失敗：{exc}")

    render_walk_forward_guide(key_prefix="tab2_wf_guide")
    _render_top100_discovery_section()

    if run_wf_btn:
        tickers = parse_watchlist_text(wf_tickers_text)
        if not tickers:
            st.warning("請輸入至少一檔驗證標的。")
        else:
            bt_cache = settings.CACHE_DIR / "strict_wf_history"
            lookback_cal_days = (eval_years + 1) * 365 + 60
            bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[wf_market]

            prog = st.progress(0.0, text=f"載入 {bm_ticker} 基準指數與 {len(tickers)} 檔歷史還原權息資料...")
            bm_bundle = _load_or_fetch_history(bm_ticker, wf_market, lookback_cal_days, bt_cache)
            if bm_bundle is None:
                st.error(f"無法取得基準指數 {bm_ticker} 的歷史資料，請確認網路連線後重試。")
            else:
                bundles: Dict[str, StockRawBundle] = {}
                for idx, sym in enumerate(tickers, start=1):
                    b = _load_or_fetch_history(sym, wf_market, lookback_cal_days, bt_cache)
                    if b is not None:
                        bundles[b.ticker] = b
                    prog.progress(
                        0.05 + 0.65 * (idx / len(tickers)),
                        text=f"已載入 {idx}/{len(tickers)} 檔歷史行情 ({sym})",
                    )

                if not bundles:
                    st.error("標的池內無任何有效歷史價格資料。")
                else:
                    sweep_etf_sym = ("00864B.TWO" if wf_market == "TW" else "SGOV") if use_wf_cash_sweep else None
                    sweep_bundle = (
                        _load_or_fetch_history(sweep_etf_sym, wf_market, lookback_cal_days, bt_cache)
                        if sweep_etf_sym
                        else None
                    )
                    prog.progress(0.75, text="執行日曆時間梯次 Walk-Forward 模擬與 Newey-West HAC 檢定...")
                    wf_cfg = WalkForwardConfig(
                        market=wf_market,
                        asset_mode=wf_mode,
                        holding_days=holding_days_val,
                        rebalance_step_days=21,
                        significance_level=float(alpha_val),
                        max_single_weight=float(max_single_weight_pct) / 100.0,
                        use_regime_filter=use_regime,
                        enforce_liquidity_guard=use_liq,
                        enforce_fdr=use_fdr,
                        use_fundamental_composite_gate=use_wf_comp_gate,
                        fundamental_composite_threshold=float(wf_comp_th),
                        daily_staggered_entry=use_wf_daily_staggered,
                        idle_cash_sweep_etf=sweep_etf_sym,
                        friction=FrictionConfig.for_market(wf_market, wf_mode),
                    )
                    report = run_strict_walk_forward_backtest(
                        asset_bundles=bundles,
                        benchmark_bundle=bm_bundle,
                        config=wf_cfg,
                        idle_sweep_bundle=sweep_bundle,
                    )
                    prog.progress(0.92, text="計算組合相關性、PCA 分散度與 Block Bootstrap 壓力測試...")
                    div_diag = compute_diversification_diagnostics(
                        asset_bundles=bundles,
                        market=wf_market,
                        lookback_days=252,
                        allow_sector_network=True,
                    )
                    boot_diag = run_block_bootstrap_stress_test(
                        report=report,
                        block_size=21,
                        n_simulations=1000,
                        seed=42,
                    )
                    prog.progress(1.0, text="Walk-Forward 驗證與統計報表產出完成！")
                    st.session_state["strict_wf_report"] = report
                    st.session_state["strict_wf_tickers"] = list(bundles.keys())
                    st.session_state["strict_wf_diversification"] = div_diag
                    st.session_state["strict_wf_bootstrap"] = boot_diag
                    st.session_state["strict_wf_bundles"] = bundles
                    st.session_state["strict_wf_bm_bundle"] = bm_bundle
                    st.session_state["strict_wf_config"] = wf_cfg
                    st.session_state.pop("strict_wf_plateau", None)
                    st.session_state["strict_wf_run_seq"] = int(st.session_state.get("strict_wf_run_seq", 0)) + 1

    report: Optional[WalkForwardReport] = st.session_state.get("strict_wf_report")
    if report is None:
        st.info("請選擇軌道（ETF 或反倖存者平衡個股池）並點擊上方按鈕，即可產出完整的無作弊統計驗證報表。")
        return

    # --- 1. Statistical Verdict Banner ---
    if report.statistical_verdict.startswith("✅"):
        st.success(report.statistical_verdict, title="統計檢定判決")
    elif report.statistical_verdict.startswith("🟡"):
        st.warning(report.statistical_verdict, title="統計檢定判決")
    else:
        st.error(report.statistical_verdict, title="統計檢定判決")

    # --- 2. Executive KPI Cards ---
    fm = report.full_metrics
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("策略淨年化 (TWR)", f"{fm.net_cagr:+.2%}", f"基準年化 TWR {fm.benchmark_cagr:+.2%}")
    k2.metric("年化超額報酬", f"{fm.mean_excess_return_ann:+.2%}", f"超額 p-value {fm.excess_hac_p_value:.4f}")
    k3.metric("淨報酬 HAC t", f"{fm.net_hac_t_stat:.2f}", f"淨報酬 p-value {fm.net_hac_p_value:.4f}")
    k4.metric("策略夏普", f"{fm.sharpe_ratio:.2f}", f"基準夏普 {fm.benchmark_sharpe:.2f}")
    k5.metric("策略 MDD", f"{fm.max_drawdown:.2%}", f"基準 MDD {fm.benchmark_max_drawdown:.2%}")
    k6.metric("交易勝率 / 盈虧比", f"{fm.trade_win_rate:.1%}", f"盈虧比 {fm.payoff_ratio:.2f}")

    # --- 3. Equity Curve & Dynamic Exposure Charts ---
    if report.equity_curve:
        st.plotly_chart(_build_wf_equity_figure(report), width="stretch", alt="嚴格日曆時間 Walk-Forward 策略淨值與基準指數走勢圖")
        st.plotly_chart(_build_wf_exposure_figure(report), width="stretch", alt="Walk-Forward 動態總持股曝險比例走勢圖")

    # --- 4. IS / OOS / Full Statistical Table ---
    st.markdown("#### 1️⃣ 全期間 vs. 樣本內 (IS) vs. 樣本外 (OOS) 統計檢定表")
    seg_rows = []
    for seg in [report.full_metrics, report.in_sample_metrics, report.out_of_sample_metrics]:
        if seg is None or seg.trading_days == 0:
            continue
        seg_rows.append(
            {
                "區間": seg.segment_name,
                "起迄日期": f"{seg.start_date} ~ {seg.end_date}",
                "策略淨年化 (TWR)": seg.net_cagr,
                "基準年化 (TWR)": seg.benchmark_cagr,
                "年化超額報酬": seg.mean_excess_return_ann,
                "淨報酬 HAC t": seg.net_hac_t_stat,
                "淨報酬 p-value": seg.net_hac_p_value,
                "超額 HAC t": seg.excess_hac_t_stat,
                "超額 p-value": seg.excess_hac_p_value,
                "策略夏普": seg.sharpe_ratio,
                "基準夏普": seg.benchmark_sharpe,
                "索提諾比率": seg.sortino_ratio,
                "策略 MDD": seg.max_drawdown,
                "基準 MDD": seg.benchmark_max_drawdown,
                "月勝率": seg.monthly_win_rate,
                "交易次數": seg.trade_count,
                "交易勝率": seg.trade_win_rate,
                "盈虧比": seg.payoff_ratio,
                "平均曝險": seg.avg_exposure,
            }
        )
    if seg_rows:
        st.dataframe(
            pd.DataFrame(seg_rows).style.format(
                {
                    "策略淨年化 (TWR)": "{:+.2%}",
                    "基準年化 (TWR)": "{:+.2%}",
                    "年化超額報酬": "{:+.2%}",
                    "淨報酬 HAC t": "{:.2f}",
                    "淨報酬 p-value": "{:.4f}",
                    "超額 HAC t": "{:.2f}",
                    "超額 p-value": "{:.4f}",
                    "策略夏普": "{:.2f}",
                    "基準夏普": "{:.2f}",
                    "索提諾比率": "{:.2f}",
                    "策略 MDD": "{:.2%}",
                    "基準 MDD": "{:.2%}",
                    "月勝率": "{:.1%}",
                    "交易勝率": "{:.1%}",
                    "盈虧比": "{:.2f}",
                    "平均曝險": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="全期間、樣本內 (IS) 與樣本外 (OOS) 統計檢定與風險報酬明細表",
        )

    # --- 5. Market Regime Stability Breakdown ---
    if report.regime_breakdown:
        st.markdown("#### 2️⃣ 不同市場體制穩定度拆解（BULL 多頭 / SIDEWAYS 盤整 / BEAR 空頭）")
        reg_df = pd.DataFrame(
            [
                {
                    "市場體制": REGIME_DISPLAY_LABELS.get(r.regime, r.regime),
                    "交易日數": r.trading_days,
                    "期間佔比": r.share_of_days,
                    "策略淨年化": r.strategy_ann_return,
                    "基準年化報酬": r.benchmark_ann_return,
                    "年化超額報酬": r.excess_ann_return,
                    "策略 MDD": r.strategy_mdd,
                    "基準 MDD": r.benchmark_mdd,
                    "日勝率": r.daily_win_rate,
                    "平均曝險": r.avg_exposure,
                }
                for r in report.regime_breakdown
            ]
        )
        st.dataframe(
            reg_df.style.format(
                {
                    "期間佔比": "{:.1%}",
                    "策略淨年化 (TWR)": "{:+.2%}",
                    "基準年化 (TWR)": "{:+.2%}",
                    "年化超額報酬": "{:+.2%}",
                    "策略 MDD": "{:.2%}",
                    "基準 MDD": "{:.2%}",
                    "日勝率": "{:.1%}",
                    "平均曝險": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="不同大盤市場體制（BULL/SIDEWAYS/BEAR）下的策略與基準績效穩定度拆解表",
        )

    # --- 6. Ticker Attribution & Trade Ledger ---
    if report.ticker_attribution:
        st.markdown("#### 3️⃣ 個別標的績效歸因與交易明細")
        attr_df = pd.DataFrame(
            [
                {
                    "代號": a.ticker,
                    "名稱": a.name,
                    "交易次數": a.trades,
                    "交易勝率": a.win_rate,
                    "平均淨報酬": a.mean_net_return,
                    "組合加權貢獻": a.total_weighted_contribution,
                    "平均量化分": a.avg_quant_score,
                    "平均多尺度 Z": a.avg_tsm_z,
                    "平均 EWMA 波動": a.avg_ewma_volatility,
                }
                for a in report.ticker_attribution
            ]
        )
        st.dataframe(
            attr_df.style.format(
                {
                    "交易勝率": "{:.1%}",
                    "平均淨報酬": "{:+.2%}",
                    "組合加權貢獻": "{:+.2%}",
                    "平均量化分": "{:.1f}",
                    "平均多尺度 Z": "{:+.2f}",
                    "平均 EWMA 波動": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="個別標的交易次數、勝率、加權貢獻與平均量化因子歸因表",
        )

    if report.trades:
        with st.expander(f"檢視全部已結算交易明細（共 {len(report.trades)} 筆，含 T+1 開盤價與摩擦成本）", expanded=False):
            t_df = pd.DataFrame(
                [
                    {
                        "訊號日 T0": t.signal_date,
                        "進場日 T0+1": t.entry_date,
                        "出場日 T1": t.exit_date,
                        "代號": t.ticker,
                        "市場體制": REGIME_DISPLAY_LABELS.get(t.regime_at_signal, t.regime_at_signal),
                        "EWMA 波動": t.ewma_volatility,
                        "梯次權重": t.weight_in_tranche,
                        "進場開盤價": t.entry_open,
                        "出場開盤價": t.exit_open,
                        "毛報酬": t.gross_return,
                        "淨報酬": t.net_return,
                        "摩擦損耗": t.friction_cost,
                        "量化分": t.quant_score,
                        "HAC t": t.hac_t_stat,
                        "多尺度 Z": t.tsm_z_score,
                    }
                    for t in report.trades
                ]
            )
            st.dataframe(
                t_df.style.format(
                    {
                        "EWMA 波動": "{:.1%}",
                        "梯次權重": "{:.1%}",
                        "進場開盤價": "{:.2f}",
                        "出場開盤價": "{:.2f}",
                        "毛報酬": "{:+.2%}",
                        "淨報酬": "{:+.2%}",
                        "摩擦損耗": "{:.2%}",
                        "量化分": "{:.1f}",
                        "HAC t": "{:.2f}",
                        "多尺度 Z": "{:+.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Walk-Forward 全部已結算交易明細表",
            )

    # --- 6B. Diversification & Pseudo-Diversification Health Check (Zero-Overfitting) ---
    div_diag: Optional[DiversificationDiagnostics] = st.session_state.get("strict_wf_diversification")
    if div_diag is None:
        saved_bundles = st.session_state.get("strict_wf_bundles")
        if saved_bundles:
            div_diag = compute_diversification_diagnostics(
                asset_bundles=saved_bundles,
                market=report.market,
                lookback_days=252,
                allow_sector_network=True,
            )
            st.session_state["strict_wf_diversification"] = div_diag
        else:
            saved_tickers = st.session_state.get("strict_wf_tickers") or [a.ticker for a in report.ticker_attribution]
            if saved_tickers:
                bt_cache = settings.CACHE_DIR / "strict_wf_history"
                rehydrated: Dict[str, StockRawBundle] = {}
                for sym in saved_tickers:
                    b = load_cached_bundle(sym, cache_dir=bt_cache)
                    if b is not None:
                        rehydrated[b.ticker] = b
                if rehydrated:
                    div_diag = compute_diversification_diagnostics(
                        asset_bundles=rehydrated,
                        market=report.market,
                        lookback_days=252,
                        allow_sector_network=True,
                    )
                    st.session_state["strict_wf_diversification"] = div_diag

    st.markdown("#### 4️⃣ 組合分散度健檢（相關係數矩陣・PCA 偽分散・產業暴露歸因）")
    if div_diag is None or div_diag.universe_size < 1:
        st.info("請點擊上方「執行嚴格雙軌 Walk-Forward 驗證」按鈕重新執行一次，即可自動產出相關係數熱力圖、PCA 偽分散與產業暴露歸因健檢。")
    else:
        st.caption(
            "純診斷健檢（不改動任何選股公式與權重，零過擬合風險），協助檢視目前驗證標的池是否出現「看似分散、實質全押單一產業/因子」的隱形風險。"
        )
        if div_diag.health_level == "HEALTHY":
            st.success("標的池具備良好跨標的／跨產業實質分散度，未出現單一因子過度集中現象。", title="分散度健檢：健康")
        elif div_diag.health_level == "MODERATE":
            st.warning("標的池存在中度集中傾向，建議留意高相關配對或單一產業權重偏高問題。", title="分散度健檢：中度集中")
        else:
            st.error("標的池存在明顯偽分散或單一板塊高度集中風險，極端回檔時可能同步大跌。", title="分散度健檢：高度集中警示")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric(
            "平均兩兩相關係數",
            f"{div_diag.avg_pairwise_corr:.2f}",
            f"最高配對 {div_diag.max_corr_pair} ({div_diag.max_pairwise_corr:.2f})" if div_diag.max_corr_pair else "—",
            delta_color="off",
        )
        d2.metric(
            "PCA 第一主成分解釋力",
            f"{div_diag.pc1_variance_ratio:.1%}",
            f"等效獨立押注 {div_diag.effective_n_bets:.1f} / {div_diag.universe_size} 檔",
            delta_color="off",
        )
        d3.metric(
            "最大單一產業佔比",
            f"{div_diag.top_sector_share:.1%}",
            div_diag.top_sector or "—",
            delta_color="off",
        )
        d4.metric(
            "產業集中度 HHI",
            f"{div_diag.sector_hhi:.2f}",
            f"共涵蓋 {len(div_diag.sector_breakdown)} 個產業類別",
            delta_color="off",
        )

        col_hm, col_sec = st.columns([1.25, 1.0])
        with col_hm:
            if div_diag.universe_size >= 2 and div_diag.corr_matrix:
                st.plotly_chart(
                    _build_correlation_heatmap_figure(div_diag),
                    width="stretch",
                    alt="標的池近一年日對數報酬相關係數熱力圖，辨識高相關同漲同跌配對",
                )
            else:
                st.info("標的池需至少 2 檔標的才可繪製相關係數熱力圖。")
        with col_sec:
            if div_diag.sector_breakdown:
                st.markdown("**產業暴露歸因表（等權結構）**")
                sec_df = pd.DataFrame(
                    [
                        {
                            "產業類別": s.sector,
                            "檔數": s.count,
                            "佔比": s.weight_share,
                            "涵蓋標的": s.tickers,
                        }
                        for s in div_diag.sector_breakdown
                    ]
                )
                max_ticker_chars = max((len(s.tickers) for s in div_diag.sector_breakdown), default=24)
                tickers_col_px = max(260, min(720, max_ticker_chars * 8 + 32))
                st.dataframe(
                    sec_df.style.format({"佔比": "{:.1%}"}),
                    column_config={
                        "產業類別": st.column_config.TextColumn("產業類別", width=115),
                        "檔數": st.column_config.NumberColumn("檔數", width=55),
                        "佔比": st.column_config.Column("佔比", width=70),
                        "涵蓋標的": st.column_config.TextColumn("涵蓋標的", width=tickers_col_px),
                    },
                    width="stretch",
                    hide_index=True,
                    alt="標的池各產業類別檔數、佔比與涵蓋標的歸因明細表",
                )
            for note in div_diag.summary_notes:
                st.markdown(f"- {note}")

    # --- 6C. Pre-Live Stress Testing: Block Bootstrap MDD & Parameter Plateau ---
    boot_diag: Optional[BootstrapStressReport] = st.session_state.get("strict_wf_bootstrap")
    if boot_diag is None and report.equity_curve and len(report.equity_curve) >= 40:
        boot_diag = run_block_bootstrap_stress_test(
            report=report,
            block_size=21,
            n_simulations=1000,
            seed=42,
        )
        st.session_state["strict_wf_bootstrap"] = boot_diag
    if boot_diag is not None and boot_diag.n_simulations > 0:
        st.markdown("#### 5️⃣ 上實盤前壓力測試（Block Bootstrap 最壞回撤 & 參數高原體檢）")
        if boot_diag.stress_verdict.startswith("🟢"):
            st.success(boot_diag.stress_verdict, title="區塊重採樣壓力體檢")
        elif boot_diag.stress_verdict.startswith("🟡"):
            st.warning(boot_diag.stress_verdict, title="區塊重採樣壓力體檢")
        else:
            st.error(boot_diag.stress_verdict, title="區塊重採樣壓力體檢")

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("歷史實測 MDD", f"{boot_diag.observed_mdd:.2%}", f"中位數模擬 {boot_diag.boot_mdd_p50:.2%}", delta_color="off")
        b2.metric(
            "95% 最壞情境 MDD",
            f"{boot_diag.boot_mdd_p95:.2%}",
            f"為歷史回撤 {boot_diag.mdd_p95_multiplier:.2f} 倍",
            delta_color="off",
        )
        b3.metric("99% 極端情境 MDD", f"{boot_diag.boot_mdd_p99:.2%}", f"90% 情境 {boot_diag.boot_mdd_p90:.2%}", delta_color="off")
        b4.metric(
            "正年化路徑機率",
            f"{boot_diag.prob_positive_cagr:.1%}",
            f"5% 倒楣年化 {boot_diag.boot_cagr_p05:+.1%}｜95% {boot_diag.boot_cagr_p95:+.1%}",
            delta_color="off",
        )

        st.plotly_chart(
            _build_bootstrap_mdd_figure(boot_diag),
            width="stretch",
            alt="1,000 次 21 日區塊重採樣最大回撤分布直方圖，標示歷史實測 MDD 與 95% 最壞情境 MDD",
        )

        # On-demand 3x3 Parameter Plateau Check
        wf_bundles_saved = st.session_state.get("strict_wf_bundles")
        wf_bm_saved = st.session_state.get("strict_wf_bm_bundle")
        wf_cfg_saved = st.session_state.get("strict_wf_config")
        if wf_bundles_saved and wf_bm_saved and wf_cfg_saved:
            with st.container(border=True, key="wf_plateau_container"):
                cp1, cp2 = st.columns([2.4, 1.0], vertical_alignment="center")
                cp1.markdown(
                    "**🧪 3×3 參數高原敏感度檢驗（防過擬合針尖）**  \n"
                    "掃描目前「持有期 × 顯著水準 α」周邊 9 組鄰近參數，檢驗策略是否位於穩健高原。"
                    "（提醒：僅供穩健度體檢，**切勿依單一最高格反覆調參**以免二次過擬合。）"
                )
                run_plateau_btn = cp2.button(
                    "🧪 執行 3×3 參數高原體檢",
                    width="stretch",
                    key="btn_run_wf_plateau",
                )
                plateau_progress_slot = st.empty()
                if run_plateau_btn:
                    plateau_prog = plateau_progress_slot.progress(
                        0.0, text="初始化 3×3 鄰近參數高原敏感度檢驗..."
                    )

                    def _on_plateau_progress(pct: float, msg: str) -> None:
                        plateau_prog.progress(pct, text=msg)

                    plateau_rep = run_parameter_plateau_check(
                        asset_bundles=wf_bundles_saved,
                        benchmark_bundle=wf_bm_saved,
                        base_config=wf_cfg_saved,
                        progress_callback=_on_plateau_progress,
                    )
                    plateau_progress_slot.empty()
                    st.session_state["strict_wf_plateau"] = plateau_rep

                plateau_saved: Optional[ParameterPlateauReport] = st.session_state.get("strict_wf_plateau")
                if plateau_saved is not None and plateau_saved.cells:
                    if plateau_saved.plateau_verdict.startswith("🟢"):
                        st.success(plateau_saved.plateau_verdict, title="參數高原判決")
                    elif plateau_saved.plateau_verdict.startswith("🟡"):
                        st.warning(plateau_saved.plateau_verdict, title="參數高原判決")
                    else:
                        st.error(plateau_saved.plateau_verdict, title="參數高原判決")

                    st.plotly_chart(
                        _build_plateau_heatmap_figure(plateau_saved),
                        width="stretch",
                        alt="3x3 持有期與統計顯著水準鄰近參數夏普熱力圖，檢驗策略是否位於穩健高原",
                    )
                    p_df = pd.DataFrame(
                        [
                            {
                                "設定": "★ 基準" if c.is_base else "鄰近",
                                "持有期 (日)": c.holding_days,
                                "顯著水準 α": c.significance_level,
                                "全期淨年化": c.full_cagr,
                                "樣本外年化 (OOS)": c.oos_cagr,
                                "策略夏普": c.sharpe,
                                "策略 MDD": c.mdd,
                                "Calmar": c.calmar,
                                "交易次數": c.trade_count,
                            }
                            for c in plateau_saved.cells
                        ]
                    )
                    st.dataframe(
                        p_df.style.format(
                            {
                                "顯著水準 α": "{:.3f}",
                                "全期淨年化": "{:+.2%}",
                                "樣本外年化 (OOS)": "{:+.2%}",
                                "策略夏普": "{:.2f}",
                                "策略 MDD": "{:.2%}",
                                "Calmar": "{:.2f}",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                        alt="3x3 鄰近參數敏感度完整績效與回撤對照表",
                    )

    # --- 7. Full Downloadable Objective Report ---
    md_text = generate_markdown_report(report)
    with st.container(border=True):
        c_rep1, c_rep2, c_rep3 = st.columns([2, 1, 1], vertical_alignment="center")
        c_rep1.markdown("**完整客觀統計驗證報表（匯出備存或深入檢閱）**")
        c_rep2.download_button(
            label="下載 Markdown 報表 (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"strict_wf_report_{report.market}_{report.asset_mode}_{date.today().isoformat()}.md",
            mime="text/markdown",
            width="stretch",
            key="dl_wf_md",
        )
        c_rep3.download_button(
            label="下載原始 JSON 數據 (.json)",
            data=report.model_dump_json(indent=2).encode("utf-8"),
            file_name=f"strict_wf_report_{report.market}_{report.asset_mode}_{date.today().isoformat()}.json",
            mime="application/json",
            width="stretch",
            key="dl_wf_json",
        )
        with st.expander("展開閱讀完整 Markdown 驗證報表", expanded=False):
            st.markdown(md_text)


def _is_cloud_environment() -> bool:
    """Detect whether running on memory-constrained Streamlit Community Cloud (1 GB RAM)."""
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("STREAMLIT_CLOUD"):
        return True
    return "/mount/src/" in Path(__file__).as_posix()


def _render_top100_discovery_section() -> None:
    """Render the zero-latency Top-100 US & TW Green/Yellow discovery report panel in Tab 2."""
    report = load_latest_discovery_report()
    gen_time = report.get("generated_at", "尚未產出") if isinstance(report, dict) else "尚未產出"
    exp_title = f"🔎 百大權值股・綠燈／黃燈組合定期探勘報表（最新更新：{gen_time}）"

    with st.expander(exp_title, expanded=False):
        st.caption(
            "以美股前 100 大與台股前 100 大上市權值股為樣本池，執行「一次性訊號預計算 + 向量化 Beam Search + "
            "原引擎嚴格雙軌精確驗證」，篩出過去 5 年達 🟢 綠燈與 🟡 黃燈的重點組合清單。"
            "（提醒：歷史多組合搜尋存在資料探勘偏差，請搭配『全百大無挑股基準』與跨產業分散原則判讀。）"
        )

        if not isinstance(report, dict) or not report.get("markets"):
            st.info("目前尚未產出百大探勘報表。請在 GitHub Actions 執行「Quarterly Top 100 Discovery」或於本機點擊下方按鈕產出。")
        else:
            params = report.get("params", {})
            comp_txt = (
                f"綜合分數 **>= {float(params.get('composite_threshold', 65.0)):.0f}**"
                if params.get("use_composite_gate", False)
                else "純量化（未開綜合分數）"
            )
            entry_txt = "期內每日分批進場" if params.get("daily_staggered_entry", False) else "純 T0 單日進場"
            sw_etf = params.get("idle_cash_sweep_etf")
            sweep_txt = f"閒置停泊 **{sw_etf}**" if sw_etf else "閒置現金 0%"
            st.caption(
                f"📌 探勘參數：實際評估 **{params.get('eval_years', 5)} 年**（+1 年暖機）｜"
                f"持有期 **{params.get('holding_days', 21)} 交易日**｜"
                f"單檔上限 **{int(float(params.get('max_single_weight', 0.25)) * 100)}%**｜"
                f"{comp_txt}｜**{entry_txt}**｜{sweep_txt}｜"
                f"顯著水準 α = **{params.get('significance_level', 0.10)}**"
            )

            sub_us, sub_tw = st.tabs(["🇺🇸 美股前 100 大（綠燈／黃燈）", "🇹🇼 台股前 100 大（綠燈／黃燈）"])

            for sub_tab, mkt_code, preset_key in [
                (sub_us, "US", "US 反倖存者平衡個股 (軌道 B)"),
                (sub_tw, "TW", "TW 反倖存者平衡個股 (軌道 B)"),
            ]:
                with sub_tab:
                    m_data = report.get("markets", {}).get(mkt_code, {})
                    if not m_data:
                        st.warning(f"尚無 {mkt_code} 市場探勘資料。")
                        continue

                    pools = m_data.get("top_portfolios", [])

                    def _resolve_pool_tier(p: dict) -> tuple[str, str]:
                        if p.get("status") == "GREEN":
                            return "GREEN", "🟢 綠燈"
                        sub = p.get("yellow_subtype")
                        if sub == "YELLOW_A":
                            return "YELLOW_A", "🟡 黃燈 A (風控勝)"
                        if sub == "YELLOW_B":
                            return "YELLOW_B", "🟡 黃燈 B (買大盤佳)"
                        verdict_str = str(p.get("verdict", ""))
                        if "風控顯著改善" in verdict_str:
                            return "YELLOW_A", "🟡 黃燈 A (風控勝)"
                        if "未擊敗大盤" in verdict_str:
                            return "YELLOW_B", "🟡 黃燈 B (買大盤佳)"
                        # Fallback to exact risk-improvement rule
                        bm_sh = float(p.get("benchmark_sharpe", m_data.get("benchmark_sharpe", 0.0)))
                        bm_mdd = float(p.get("benchmark_mdd", m_data.get("benchmark_mdd", -0.25)))
                        risk_ok = (float(p.get("sharpe", 0.0)) > bm_sh) or (
                            abs(float(p.get("mdd", -1.0))) < abs(bm_mdd) * 0.80
                        )
                        return ("YELLOW_A", "🟡 黃燈 A (風控勝)") if risk_ok else ("YELLOW_B", "🟡 黃燈 B (買大盤佳)")

                    greens = [p for p in pools if _resolve_pool_tier(p)[0] == "GREEN"]
                    yellow_a = [p for p in pools if _resolve_pool_tier(p)[0] == "YELLOW_A"]
                    yellow_b = [p for p in pools if _resolve_pool_tier(p)[0] == "YELLOW_B"]
                    baseline = m_data.get("baseline_all100", {})

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric(
                        "🟢 綠 / 🟡 黃A(風控勝) / 黃B",
                        f"{len(greens)} 綠 / {len(yellow_a)} 黃A / {len(yellow_b)} 黃B",
                    )
                    k2.metric(
                        f"基準年化 ({m_data.get('benchmark_ticker', '')})",
                        f"{float(m_data.get('benchmark_cagr', 0.0)):+.2%}",
                        f"夏普 {float(m_data.get('benchmark_sharpe', 0.0)):.2f}",
                        delta_color="off",
                    )
                    k3.metric(
                        "全百大無挑股年化",
                        f"{float(baseline.get('full_cagr', 0.0)):+.2%}",
                        f"夏普 {float(baseline.get('sharpe', 0.0)):.2f}｜MDD {float(baseline.get('mdd', 0.0)):.1%}",
                        delta_color="off",
                    )
                    k4.metric(
                        "樣本池與評估組數",
                        f"{m_data.get('loaded_tickers_count', 0)} 檔",
                        f"評估 {int(m_data.get('subsets_evaluated', 0)):,} 組",
                        delta_color="off",
                    )

                    src_label = m_data.get("universe_source", "")
                    subsets_eval = max(2, int(m_data.get("subsets_evaluated", 100)))
                    active_cnt = int(
                        m_data.get("dsr_effective_trials")
                        or m_data.get("active_signal_tickers_count")
                        or m_data.get("loaded_tickers_count")
                        or subsets_eval
                    )
                    n_eff_trials = max(2, min(subsets_eval, active_cnt))
                    eval_yrs = int(params.get("eval_years", 5))
                    default_tdays = max(252, eval_yrs * 252)
                    sample_hurdle = (
                        float(pools[0].get("dsr_hurdle_sharpe"))
                        if pools and pools[0].get("dsr_hurdle_sharpe") is not None and m_data.get("dsr_effective_trials")
                        else estimate_dsr_from_summary(1.0, default_tdays, n_eff_trials).hurdle_sharpe_ann
                    )
                    st.caption(
                        f"評估區間：`{m_data.get('eval_start_date', '')}` ～ `{m_data.get('eval_end_date', '')}`｜"
                        f"名單來源：`{src_label}`｜"
                        f"🛡️ **DSR 多重檢定門檻夏普（原始搜尋 {subsets_eval:,} 組 → 等效獨立自由度 $N_{{\\text{{eff}}}}={n_eff_trials}$ 次）：`{sample_hurdle:.2f}`**"
                    )

                    if not pools:
                        st.warning("本期探勘未發現達 🟡 黃燈以上之投資組合。")
                    else:
                        rows = []
                        for p in pools:
                            _, badge = _resolve_pool_tier(p)
                            if p.get("dsr") is not None and p.get("dsr_badge") and m_data.get("dsr_effective_trials"):
                                dsr_val = float(p["dsr"])
                                dsr_tag = str(p["dsr_badge"])
                            else:
                                dsr_est = estimate_dsr_from_summary(
                                    annualized_sharpe=float(p.get("sharpe", 0.0)),
                                    trading_days=int(p.get("trading_days", default_tdays)),
                                    n_trials=n_eff_trials,
                                    skewness=float(p.get("skewness", 0.0)),
                                    kurtosis=float(p.get("kurtosis", 3.0)),
                                )
                                dsr_val = dsr_est.dsr_probability
                                dsr_tag = dsr_est.badge
                            rows.append(
                                {
                                    "燈號": badge,
                                    "DSR 評級": dsr_tag,
                                    "DSR 校正勝率": dsr_val,
                                    "檔數": int(p.get("pool_size", 0)),
                                    "標的組合清單": p.get("tickers_label", ""),
                                    "全期淨年化": float(p.get("full_cagr", 0.0)),
                                    "樣本內年化": float(p.get("is_cagr", 0.0)),
                                    "樣本外年化": float(p.get("oos_cagr", 0.0)),
                                    "OOS 淨報酬 p": float(p.get("oos_net_p", 1.0)),
                                    "OOS 超額 p": float(p.get("oos_excess_p", 1.0)),
                                    "策略夏普": float(p.get("sharpe", 0.0)),
                                    "策略 MDD": float(p.get("mdd", 0.0)),
                                    "交易次數": int(p.get("total_trades", 0)),
                                }
                            )
                        df_disc = pd.DataFrame(rows)
                        st.dataframe(
                            df_disc.style.format(
                                {
                                    "DSR 校正勝率": "{:.1%}",
                                    "全期淨年化": "{:+.2%}",
                                    "樣本內年化": "{:+.2%}",
                                    "樣本外年化": "{:+.2%}",
                                    "OOS 淨報酬 p": "{:.4f}",
                                    "OOS 超額 p": "{:.4f}",
                                    "策略夏普": "{:.2f}",
                                    "策略 MDD": "{:.2%}",
                                }
                            ),
                            column_config={
                                "燈號": st.column_config.TextColumn("燈號", width=165),
                                "DSR 評級": st.column_config.TextColumn("DSR 評級", width=110),
                            },
                            width="stretch",
                            hide_index=True,
                            alt=f"{mkt_code} 前 100 大嚴格雙軌綠燈與黃燈探勘排行表（含 DSR 多重檢定防過擬合評級）",
                        )

                        # One-click inject into Tab 2 Walk-Forward form above
                        pick_options = [
                            f"{_resolve_pool_tier(p)[1]} ({p['pool_size']}檔 | 年化 {p['full_cagr']:+.1%} | 夏普 {p['sharpe']:.2f}) {p['tickers_label']}"
                            for p in pools
                        ]
                        c_sel, c_btn = st.columns([3, 1], vertical_alignment="bottom")
                        chosen_idx = c_sel.selectbox(
                            "選擇任一探勘組合帶入上方嚴格雙軌驗證框",
                            options=list(range(len(pick_options))),
                            format_func=lambda idx: pick_options[idx],
                            key=f"wf_disc_pick_{mkt_code}",
                        )
                        if c_btn.button(
                            "📥 一鍵帶入驗證",
                            width="stretch",
                            key=f"wf_disc_apply_{mkt_code}",
                        ):
                            selected_pool = pools[chosen_idx]
                            st.session_state["_wf_apply_discovery"] = {
                                "preset_key": preset_key,
                                "tickers_text": selected_pool.get("tickers_label", ""),
                            }
                            st.rerun()

        st.divider()
        st.markdown("**🔄 重新抓取當下最新前 100 大權值股並重算報表**")
        if _is_cloud_environment():
            st.info(
                "偵測到目前位於 **Streamlit Cloud 免費雲端（1 GB RAM 限制）**，直接於網頁重算 200 檔易觸發記憶體不足。"
                "請改用 **GitHub Actions（免費 7 GB RAM）** 每季自動重跑，或點下方按鈕隨時手動觸發 `Run workflow`（約 2 分鐘即自動更新本報表）："
            )
            st.link_button(
                "🚀 前往 GitHub Actions 手動觸發最新百大探勘",
                url="https://github.com/davidleeguanwei/TSM_QuantAnalyzeSystem/actions/workflows/quarterly_discovery.yml",
                width="stretch",
            )
        else:
            c_loc1, c_loc2 = st.columns([2.2, 1], vertical_alignment="center")
            c_loc1.caption(
                "目前為本機電腦環境（記憶體充裕），可直接重新抓取最新美股／台股前 100 大成分股與 6 年還原行情並更新報表（約需 1.5～2.5 分鐘）。"
            )
            if c_loc2.button("🖥️ 本機立即重算百大探勘", width="stretch", key="wf_disc_run_local"):
                with st.spinner("正在抓取最新美股與台股前 100 大權值股並執行向量化探勘與精確驗證（約 2 分鐘）..."):
                    try:
                        run_full_top100_discovery(
                            eval_years=5,
                            holding_days=21,
                            max_single_weight=0.25,
                            use_composite_gate=True,
                            composite_threshold=65.0,
                            daily_staggered_entry=True,
                            idle_cash_sweep_etf="SGOV",
                            allow_network=True,
                        )
                        st.success("✅ 最新百大權值股探勘報表已更新！")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"百大探勘執行失敗：{exc}")
