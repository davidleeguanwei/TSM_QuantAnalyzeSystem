"""Streamlit UI components for Strict Dual-Track Walk-Forward Verification & Objective Reports."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import BASE_DIR, settings
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, MarketRegimeState
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    WalkForwardReport,
    generate_markdown_report,
    run_strict_walk_forward_backtest,
)
from models.schemas import AssetModeType, FinalStockReport, MarketType, QuantCheckResult, StockRawBundle
from services.cache import load_cached_bundle, save_cached_bundle
from services.metrics_guide_ui import render_walk_forward_guide
from services.pipeline import load_watchlist_file, parse_watchlist_text
from services.report_formatter import generate_live_screening_markdown_report
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock

PRESET_WATCHLISTS: Dict[str, tuple[MarketType, AssetModeType, Path]] = {
    "US 跨資產 ETF (軌道 A)": ("US", "ETF", BASE_DIR / "configs" / "us_etf_watchlist.txt"),
    "TW 核心 ETF (軌道 A)": ("TW", "ETF", BASE_DIR / "configs" / "tw_etf_watchlist.txt"),
    "US 反倖存者平衡個股 (軌道 B)": ("US", "STOCK", BASE_DIR / "configs" / "us_balanced_watchlist.txt"),
    "TW 反倖存者平衡個股 (軌道 B)": ("TW", "STOCK", BASE_DIR / "configs" / "tw_balanced_watchlist.txt"),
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
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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
            c1, c2, c3, c4 = st.columns(4)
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
    st.table(
        df_full.style.format(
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
        ),
        border="horizontal",
        width="stretch",
        hide_index=True,
        alt="全體觀察名單雙軌量化檢定明細與客觀判定說明（自動換行展開）",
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

    with st.container(border=True):
        preset_choice = st.segmented_control(
            "選擇驗證軌道與預設標的池",
            options=list(PRESET_WATCHLISTS.keys()),
            default="US 跨資產 ETF (軌道 A)",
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
                default=63,
                key="wf_holding_days",
            )
            holding_days_val = int(holding_days or 63)

        c_opt1, c_opt2, c_opt3, c_opt4, c_opt5 = st.columns([1.0, 1.0, 1.1, 0.9, 1.0])
        use_regime = c_opt1.toggle("啟用大盤體制濾網", value=True, key="wf_use_regime")
        use_liq = c_opt2.toggle("啟用流動性濾網 (ADV)", value=True, key="wf_use_liq")
        use_fdr = c_opt3.toggle("啟用 BH-FDR 多重檢定校正", value=False, key="wf_use_fdr")
        alpha_val = c_opt4.number_input(
            "統計顯著水準 α",
            min_value=0.01,
            max_value=0.10,
            value=0.05,
            step=0.01,
            help="容忍『誤判純靠運氣為真趨勢』的最大誤報機率上限（預設 0.05 = 95% 信心水準）。同時控制：① 每月選股進場門檻 (hac_p < α、BH-FDR fdr_q < α)；② 回測頂部統計判決門檻 (淨報酬與超額 p-value < α)。",
            key="wf_alpha",
        )
        max_single_weight_pct = c_opt5.number_input(
            "單檔權重上限 (%)",
            min_value=5,
            max_value=100,
            value=100,
            step=5,
            help="預設 100%（多檔同日過關且加總超過新梯次配額上限時仍會自動等比縮放）；若需強制分散可調低至 25%～50%",
            key="wf_max_single_weight_pct",
        )

        run_wf_btn = st.button(
            "執行防作弊 Walk-Forward 統計驗證",
            type="primary",
            width="stretch",
            key="wf_run_btn",
        )

    render_walk_forward_guide(key_prefix="tab2_wf_guide")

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
                        friction=FrictionConfig.for_market(wf_market, wf_mode),
                    )
                    report = run_strict_walk_forward_backtest(
                        asset_bundles=bundles,
                        benchmark_bundle=bm_bundle,
                        config=wf_cfg,
                    )
                    prog.progress(1.0, text="Walk-Forward 驗證與統計報表產出完成！")
                    st.session_state["strict_wf_report"] = report
                    st.session_state["strict_wf_tickers"] = list(bundles.keys())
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
    k1.metric("策略淨年化", f"{fm.net_cagr:+.2%}", f"基準年化報酬 {fm.benchmark_cagr:+.2%}")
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
                "策略淨年化": seg.net_cagr,
                "基準年化報酬": seg.benchmark_cagr,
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
                    "策略淨年化": "{:+.2%}",
                    "基準年化報酬": "{:+.2%}",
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
                    "策略淨年化": "{:+.2%}",
                    "基準年化報酬": "{:+.2%}",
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
