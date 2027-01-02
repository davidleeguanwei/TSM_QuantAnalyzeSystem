"""Stage 4 Streamlit interactive dashboard for Submartingale Dual-Market Screener."""

from __future__ import annotations

import calendar
import html
import importlib
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import BASE_DIR, settings
from engines.ai_evaluator import compute_dynamic_pillar_weights
import engines.backtester as _backtester_mod
if not hasattr(_backtester_mod, "compute_checkpoint_portfolio_analytics"):
    importlib.reload(_backtester_mod)
from engines.backtester import (
    BacktestConfig,
    BacktestSummaryReport,
    compute_checkpoint_portfolio_analytics,
    run_backtest,
    simulate_intra_period_daily_entries,
)
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, classify_market_regime
from engines.top100_discovery import load_latest_discovery_report
from models.schemas import (
    FinalStockReport,
    MarketType,
    NewsAuditItem,
    PillarScoreBreakdown,
    PointInTimeFundamentals,
    QuantCheckResult,
    StockRawBundle,
)
from services.cache import load_cached_bundle
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock
from services.pipeline import (
    load_latest_quant_results,
    load_latest_reports,
    load_watchlist_file,
    parse_watchlist_text,
    run_screening_pipeline,
)
from services.dca_dashboard_ui import render_dca_benchmark_tab
from services.metrics_guide_ui import render_backtest_ai_guide, render_live_screening_guide
from services.portfolio_ui import render_historical_portfolio_tab
from services.stock_ranking_ui import render_stock_ranking_tab, render_ticker_deep_dive_page
from services.tranche_ui import render_strategy_tranche_panel
from services.wf_dashboard_ui import (
    render_live_detailed_analysis_report,
    render_strict_walk_forward_tab,
)

TW_WATCHLIST_PATH = BASE_DIR / "configs" / "tw_watchlist.txt"
US_WATCHLIST_PATH = BASE_DIR / "configs" / "us_watchlist.txt"

VERDICT_BADGES = {
    "STRONG": "🟢 STRONG",
    "MODERATE": "🔵 MODERATE",
    "NEUTRAL": "⚪ NEUTRAL",
    "WEAK": "🟡 WEAK",
    "BROKEN": "🔴 BROKEN",
}

SOURCE_TIER_LABELS = {
    "TIER1_INSTITUTIONAL": "🏛️ 一級權威 (TIER1)",
    "TIER2_FINANCIAL_MEDIA": "📰 二級財經媒體 (TIER2)",
    "TIER2_OPINION_BLOG": "📝 二級專欄 (TIER2)",
    "UNKNOWN": "❓ 未知來源 (UNKNOWN)",
}

CONTENT_TYPE_LABELS = {
    "OBJECTIVE_FACT": "✅ 客觀事實",
    "SUBJECTIVE_OPINION": "⚠️ 主觀情緒雜訊",
    "MIXED": "🔀 事實與評論混合",
}


def _compute_cutoff_regime_multipliers(
    market: str, cutoff_dates: Sequence[str]
) -> tuple[Dict[str, float], Dict[str, str]]:
    """Compute strictly point-in-time market regime risk_multiplier (1.0/0.5/0.0) for each cutoff T0."""
    if not cutoff_dates:
        return {}, {}
    mkt: MarketType = "TW" if market == "TW" else "US"
    bm_ticker = DEFAULT_BENCHMARK_BY_MARKET[mkt]
    bm_bundle: Optional[StockRawBundle] = None
    earliest = min(cutoff_dates)
    earliest_dt = date.fromisoformat(earliest)
    required_bm_start = (earliest_dt - timedelta(days=380)).isoformat()
    for cdir in (settings.CACHE_DIR / "strict_wf_history", settings.CACHE_DIR):
        b = load_cached_bundle(bm_ticker, cache_dir=cdir)
        if b is not None and len(b.prices) >= 260 and b.prices[0].date <= required_bm_start:
            bm_bundle = b
            break
    if bm_bundle is None:
        try:
            fetcher = fetch_tw_stock if mkt == "TW" else fetch_us_stock
            needed_days = max(3 * 365 + 120, (_taipei_today() - earliest_dt).days + 420)
            bm_bundle = fetcher(
                ticker=bm_ticker,
                lookback_days=needed_days,
                fetch_news=False,
                use_cache=False,
                cache_dir=settings.CACHE_DIR / "strict_wf_history",
            )
        except Exception:
            return {}, {}

    mult_map: Dict[str, float] = {}
    label_map: Dict[str, str] = {}
    for d in cutoff_dates:
        past_pts = [p for p in bm_bundle.prices if p.date <= d]
        st_reg = classify_market_regime(
            past_pts, market=mkt, benchmark_ticker=bm_ticker, as_of_date=d
        )
        mult_map[d] = float(st_reg.risk_multiplier)
        label_map[d] = str(st_reg.regime)
    return mult_map, label_map


def _get_top100_best_tickers(market_code: str) -> tuple[List[str], str]:
    """Return (#1 best portfolio tickers, generated_at) from latest Top-100 discovery report."""
    report = load_latest_discovery_report()
    if not isinstance(report, dict):
        return [], ""
    gen_at = str(report.get("generated_at", "")).strip()
    m_data = report.get("markets", {}).get(market_code, {})
    pools = m_data.get("top_portfolios", []) if isinstance(m_data, dict) else []
    if not pools:
        return [], gen_at
    best = pools[0]
    raw_tickers = best.get("tickers") or []
    if raw_tickers:
        return [str(t).strip() for t in raw_tickers if str(t).strip()], gen_at
    label = str(best.get("tickers_label", "")).strip()
    if label:
        return [t.strip() for t in label.split(",") if t.strip()], gen_at
    return [], gen_at


def _is_tw_ticker_symbol(sym: str) -> bool:
    s = sym.strip().upper()
    return bool(s) and (s.endswith(".TW") or s.endswith(".TWO") or s[0].isdigit())


def _load_default_watchlist_str(market_choice: str) -> str:
    daily_path = BASE_DIR / "configs" / "daily_watchlist.txt"
    daily_all = load_watchlist_file(daily_path) if daily_path.exists() else []
    tw_daily = [t for t in daily_all if _is_tw_ticker_symbol(t)]
    us_daily = [t for t in daily_all if not _is_tw_ticker_symbol(t)]

    if market_choice == "TW":
        if tw_daily:
            return ", ".join(tw_daily)
        tw_top100 = BASE_DIR / "configs" / "tw_top100_watchlist.txt"
        if tw_top100.exists():
            return ", ".join(load_watchlist_file(tw_top100))
        if TW_WATCHLIST_PATH.exists():
            return ", ".join(load_watchlist_file(TW_WATCHLIST_PATH))
        return ""
    if market_choice == "US":
        if us_daily:
            return ", ".join(us_daily)
        us_top50 = BASE_DIR / "configs" / "us_top50_watchlist.txt"
        if us_top50.exists():
            return ", ".join(load_watchlist_file(us_top50))
        if US_WATCHLIST_PATH.exists():
            return ", ".join(load_watchlist_file(US_WATCHLIST_PATH))
        return ""
    # Dual-market (ALL): full daily watchlist (US Top-50 + TW Top-100)
    if daily_all:
        return ", ".join(list(dict.fromkeys(daily_all)))
    tw = load_watchlist_file(TW_WATCHLIST_PATH) if TW_WATCHLIST_PATH.exists() else []
    us = load_watchlist_file(US_WATCHLIST_PATH) if US_WATCHLIST_PATH.exists() else []
    return ", ".join(list(dict.fromkeys(us + tw)))


def _find_cached_bundle_for_ticker(ticker: str) -> Optional[StockRawBundle]:
    """Load today's cached bundle, or fallback to the most recent cached JSON for this ticker."""
    today_bundle = load_cached_bundle(ticker)
    if today_bundle is not None:
        return today_bundle
    cache_dir = settings.CACHE_DIR
    if not cache_dir.exists():
        return None
    safe_ticker = ticker.strip().upper().replace("/", "_").replace("\\", "_")
    matches = sorted(cache_dir.glob(f"{safe_ticker}_*.json"), key=lambda p: p.name, reverse=True)
    if not matches:
        return None
    try:
        return StockRawBundle.model_validate_json(matches[0].read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_drift_cone_figure(report: FinalStockReport, bundle: Optional[StockRawBundle]) -> go.Figure:
    """Plot 1-year Adjusted Close + 60D MA + Theoretical Expected Drift Cone."""
    fig = go.Figure()

    if bundle is not None and bundle.prices:
        sorted_prices = sorted(bundle.prices, key=lambda p: p.date)
        dates = [p.date for p in sorted_prices]
        closes = np.array([p.close for p in sorted_prices], dtype=float)
        ma60 = pd.Series(closes).rolling(window=60).mean()

        n = len(closes)
        t_years = np.arange(n, dtype=float) / 252.0
        mu = report.quant.annualized_log_return
        sigma = report.quant.annualized_volatility

        p0 = closes[0]
        expected_drift = p0 * np.exp(mu * t_years)
        upper_band = p0 * np.exp(mu * t_years + sigma * np.sqrt(t_years))
        lower_band = p0 * np.exp(mu * t_years - sigma * np.sqrt(t_years))

        fig.add_trace(
            go.Scatter(
                x=dates,
                y=upper_band,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=lower_band,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(46, 134, 222, 0.14)",
                name="理論漂移區間 (±1σ)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=expected_drift,
                mode="lines",
                line=dict(color="#2e86de", dash="dash", width=2),
                name="理論期望漂移軌道 (E[S_t])",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=ma60,
                mode="lines",
                line=dict(color="#f39c12", width=1.8),
                name="60 日移動平均線",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=closes,
                mode="lines",
                line=dict(color="#10ac84", width=2.4),
                name="還原權息收盤價",
            )
        )
    else:
        # Render theoretical drift trajectory when historical OHLCV cache is absent
        days = np.arange(0, 252, dtype=float)
        t_years = days / 252.0
        mu = report.quant.annualized_log_return
        sigma = report.quant.annualized_volatility
        expected = 100.0 * np.exp(mu * t_years)
        upper = 100.0 * np.exp(mu * t_years + sigma * np.sqrt(t_years))
        lower = 100.0 * np.exp(mu * t_years - sigma * np.sqrt(t_years))

        fig.add_trace(go.Scatter(x=days, y=upper, mode="lines", line=dict(width=0), showlegend=False))
        fig.add_trace(
            go.Scatter(
                x=days,
                y=lower,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(46, 134, 222, 0.14)",
                name="理論漂移區間 (±1σ)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=days,
                y=expected,
                mode="lines",
                line=dict(color="#2e86de", dash="dash", width=2),
                name="標準化理論漂移軌道 (基準=100)",
            )
        )

    fig.update_layout(
        title=f"{report.ticker} ({report.name}) 還原股價與 Submartingale 理論漂移軌道",
        xaxis_title="交易日期",
        yaxis_title="還原股價",
        hovermode="x unified",
        template="plotly_white",
        height=490,
        margin=dict(t=72, b=165, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.46,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _style_verdict_column(val: str) -> str:
    if "STRONG" in val:
        return "background-color: #d4edda; color: #155724; font-weight: bold;"
    if "BROKEN" in val:
        return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
    if "MODERATE" in val:
        return "background-color: #d1ecf1; color: #0c5460; font-weight: bold;"
    if "NEUTRAL" in val:
        return "background-color: #e2e3e5; color: #383d41; font-weight: bold;"
    return "background-color: #fff3cd; color: #856404;"


def _render_fundamentals_panel(
    fundamentals: Optional[PointInTimeFundamentals],
    pillar_scores: Optional[PillarScoreBreakdown] = None,
) -> None:
    """Render structured Point-in-Time Fundamentals & anti-chasing health check panel."""
    st.markdown("##### 📊 基本面與防追高體檢指標（Point-in-Time Fundamentals）")
    if fundamentals is None:
        st.caption("（無基本面與估值快照資料，已按其餘有效支柱權重進行評估）")
    else:
        c1, c2, c3, c4 = st.columns(4)
        rev_yoy_str = f"{fundamentals.latest_revenue_yoy:+.1%}" if fundamentals.latest_revenue_yoy is not None else "N/A"
        rev_acc_delta = (
            f"增速 {fundamentals.revenue_acceleration:+.1%} ({'加速' if fundamentals.revenue_acceleration > 0 else '減速'})"
            if fundamentals.revenue_acceleration is not None
            else "無前期增速對照"
        )
        c1.metric("最新季營收 YoY", rev_yoy_str, rev_acc_delta)

        fcf_margin_str = f"{fundamentals.fcf_margin:.1%}" if fundamentals.fcf_margin is not None else "N/A"
        if fundamentals.fcf_is_positive_and_growing is True:
            fcf_status = "🟢 FCF 為正且成長"
        elif fundamentals.fcf_is_positive_and_growing is False:
            fcf_status = "🔴 FCF 轉負或衰退"
        else:
            fcf_status = "無 FCF 成長對照"
        c2.metric("自由現金流利潤率", fcf_margin_str, fcf_status)

        eps_surp_str = (
            f"{fundamentals.earnings_surprise_pct:+.2f}%"
            if fundamentals.earnings_surprise_pct is not None
            else "N/A"
        )
        pe_str = f"{fundamentals.ttm_pe_at_t0:.1f}x" if fundamentals.ttm_pe_at_t0 is not None else "N/A"
        pe_pct_str = (
            f"近1年百分位 {fundamentals.pe_1y_percentile:.0f}%"
            + (" ⚠️高位" if fundamentals.pe_1y_percentile > 90.0 else "")
            if fundamentals.pe_1y_percentile is not None
            else "無 P/E 百分位"
        )
        c3.metric("TTM 本益比 / EPS 驚奇", f"{pe_str} ({eps_surp_str})", pe_pct_str)

        ma200_str = (
            f"{fundamentals.ma200_extension_pct:+.1%}"
            if fundamentals.ma200_extension_pct is not None
            else "N/A"
        )
        crowd_flags = []
        if fundamentals.ma200_extension_pct is not None and fundamentals.ma200_extension_pct > 0.35:
            crowd_flags.append("⚠️ >35% 過熱")
        if fundamentals.insider_net_sell_90d_flag is True:
            crowd_flags.append("⚠️ 內部人淨賣出")
        elif fundamentals.insider_net_sell_90d_flag is False:
            crowd_flags.append("無顯著內部人賣壓")
        c4.metric("200日年線乖離率", ma200_str, " | ".join(crowd_flags) if crowd_flags else "無籌碼訊號")

        if any(
            getattr(fundamentals, f, None) is not None
            for f in ("gross_margin", "operating_margin", "roe_ttm", "debt_to_equity", "interest_coverage")
        ):
            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            gm_val = f"{fundamentals.gross_margin:.1%}" if fundamentals.gross_margin is not None else "N/A"
            gm_delta = (
                f"YoY {fundamentals.gross_margin_yoy_change:+.1%}"
                + (" ⚠️惡化" if fundamentals.gross_margin_yoy_change <= -0.03 else "")
                if fundamentals.gross_margin_yoy_change is not None
                else "無去年同期毛利率"
            )
            r2c1.metric("毛利率 (Gross Margin)", gm_val, gm_delta)

            opm_val = f"{fundamentals.operating_margin:.1%}" if fundamentals.operating_margin is not None else "N/A"
            roe_delta = f"TTM ROE {fundamentals.roe_ttm:.1%}" if fundamentals.roe_ttm is not None else "無 ROE 數據"
            r2c2.metric("營益率 / TTM ROE", opm_val, roe_delta)

            de_val = f"{fundamentals.debt_to_equity:.2f}x" if fundamentals.debt_to_equity is not None else "N/A"
            de_delta = (
                "⚠️ 高槓桿 (>2.0x)"
                if (fundamentals.debt_to_equity is not None and fundamentals.debt_to_equity > 2.0)
                else ("🟢 槓桿受控" if fundamentals.debt_to_equity is not None else "無負債比數據")
            )
            r2c3.metric("負債權益比 (Debt/Equity)", de_val, de_delta)

            ic_val = f"{fundamentals.interest_coverage:.1f}x" if fundamentals.interest_coverage is not None else "N/A"
            ic_delta = (
                "⚠️ 償債壓力 (<3x)"
                if (fundamentals.interest_coverage is not None and fundamentals.interest_coverage < 3.0)
                else ("🟢 償債充裕" if fundamentals.interest_coverage is not None else "無利息保障數據")
            )
            r2c4.metric("利息保障倍數 (EBIT/Int)", ic_val, ic_delta)

    if pillar_scores is not None:
        norm_weights = compute_dynamic_pillar_weights(pillar_scores)
        pillar_labels = [
            ("fundamental_quality_score", "支柱一・造血品質"),
            ("expectation_news_score", "支柱二・預期差與新聞"),
            ("valuation_margin_score", "支柱三・估值安全邊際"),
            ("crowding_extension_score", "支柱四・籌碼與乖離"),
        ]
        parts = []
        for field_name, label in pillar_labels:
            score_val = getattr(pillar_scores, field_name, None)
            if score_val is not None:
                eff_w = norm_weights.get(field_name, 0.0) * 100.0
                parts.append(f"{label} ({eff_w:.0f}%): `{score_val:.1f}`")
            else:
                parts.append(f"{label}: `N/A (權重已動態重分配)`")
        if pillar_scores.weighted_ai_score is not None:
            parts.append(f"**加權總分**: `{pillar_scores.weighted_ai_score:.1f} / 100`")
        if parts:
            st.markdown("**四大支柱加權得分拆解**：" + " ｜ ".join(parts))


def _render_news_audit_items(news_audits: List[NewsAuditItem]) -> None:
    """Render structured Fact vs. Opinion Triaging audit cards for news articles."""
    for idx, audit in enumerate(news_audits, start=1):
        tier_label = SOURCE_TIER_LABELS.get(audit.source_tier, audit.source_tier)
        type_label = CONTENT_TYPE_LABELS.get(audit.content_type, audit.content_type)
        bias_tag = " ｜ 🚩 **標題黨 / 情緒煽動警訊**" if audit.manipulation_or_bias_flag else ""
        st.markdown(f"**{idx}. {audit.title}**")
        st.markdown(f"  - **[來源等級]**：{tier_label} ｜ **[文獻性質]**：{type_label}{bias_tag}")
        if audit.extracted_facts:
            facts_str = "；".join(audit.extracted_facts)
            st.markdown(f"  - **[抽離出的純客觀事實]**：{facts_str}")
        else:
            st.markdown("  - **[抽離出的純客觀事實]**：`（無實質客觀事實，已隔離其主觀情緒推論）`")


def _split_news_header_body(snippet: str) -> tuple[str, str]:
    """Split '[DATE] [TIER] title：body' into a concise header and full body text."""
    text = (snippet or "").strip()
    if "：" in text:
        head, body = text.split("：", 1)
        return head.strip(), body.strip()
    if ": " in text:
        head, body = text.split(": ", 1)
        return head.strip(), body.strip()
    return (text[:80] + ("..." if len(text) > 80 else "")), text


def _render_collapsible_news_list(snippets: Sequence[str]) -> None:
    """Render each fetched news article as an expandable disclosure card (safe inside st.expander)."""
    cards: List[str] = []
    for idx, snippet in enumerate(snippets, start=1):
        header, body = _split_news_header_body(snippet)
        safe_header = html.escape(header)
        safe_body = html.escape(body or snippet)
        char_len = len(body or snippet)
        cards.append(
            f"""
<details style="margin: 0.35rem 0; padding: 0.5rem 0.75rem; border: 1px solid rgba(128,128,128,0.28); border-radius: 6px; background: rgba(128,128,128,0.04);">
  <summary style="cursor: pointer; font-weight: 600; line-height: 1.45;">
    {idx}. {safe_header} <span style="font-weight: 400; font-size: 0.85em; opacity: 0.72;">（點擊展開全文 · {char_len} 字）</span>
  </summary>
  <div style="margin-top: 0.55rem; padding-top: 0.5rem; border-top: 1px dashed rgba(128,128,128,0.25); white-space: pre-wrap; line-height: 1.65; font-size: 0.94em;">
{safe_body}
  </div>
</details>
"""
        )
    if cards:
        st.markdown("\n".join(cards), unsafe_allow_html=True)


def _style_quant_diagnosis_column(val: str) -> str:
    if "通過" in val:
        return "background-color: #d4edda; color: #155724; font-weight: bold;"
    return "background-color: #f8d7da; color: #721c24;"


def _render_quant_diagnostics_table(quant_results: List[QuantCheckResult]) -> None:
    """Render full-watchlist quantitative health check and regime-shift diagnostic table."""
    st.subheader("📋 全體觀察名單量化體檢與反向情境診斷總表")
    if not quant_results:
        st.caption("尚無量化體檢資料。")
        return

    diag_rows = []
    for q in quant_results:
        if q.is_statistically_submartingale or not q.rejection_reasons:
            diagnosis = "🟢 通過統計下鞅初篩"
        else:
            diagnosis = "🔴 " + "；".join(q.rejection_reasons)
        diag_rows.append(
            {
                "代號": q.ticker,
                "市場": q.market,
                "年化對數報酬率": q.annualized_log_return,
                "t 統計量": q.t_statistic,
                "單尾 p-value": q.p_value,
                "最大回撤": q.max_drawdown,
                "量化得分": q.quant_score,
                "診斷結果 / 反向情境原因": diagnosis,
            }
        )

    df_diag = pd.DataFrame(diag_rows)
    styled_diag = (
        df_diag.style.map(_style_quant_diagnosis_column, subset=["診斷結果 / 反向情境原因"])
        .format(
            {
                "年化對數報酬率": "{:.2%}",
                "t 統計量": "{:.2f}",
                "單尾 p-value": "{:.4f}",
                "最大回撤": "{:.2%}",
                "量化得分": "{:.2f}",
            }
        )
    )
    st.table(
        styled_diag,
        border="horizontal",
        width="stretch",
        hide_index=True,
        alt="全體觀察名單量化體檢與反向情境診斷總表（自動換行展開）",
    )


def _taipei_today() -> date:
    """Return current calendar date in Asia/Taipei (UTC+8) regardless of server UTC timezone."""
    return datetime.now(timezone(timedelta(hours=8))).date()


def _build_recent_month_end_dates(
    total_months: int = 36,
    reference_today: Optional[date] = None,
) -> List[str]:
    """Return chronologically sorted completed month-end dates (YYYY-MM-DD) ending before reference_today."""
    today = reference_today or _taipei_today()
    y, m = today.year, today.month
    # Start from the most recently completed calendar month (or current month if today is month-end)
    last_day_cur = calendar.monthrange(y, m)[1]
    if today.day < last_day_cur:
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    out: List[str] = []
    for _ in range(total_months):
        last_day = calendar.monthrange(y, m)[1]
        out.append(date(y, m, last_day).isoformat())
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    out.reverse()
    return out


DEFAULT_BACKTEST_DATES = _build_recent_month_end_dates(total_months=36)
DEFAULT_BACKTEST_1Y_DATES = DEFAULT_BACKTEST_DATES[-12:]


def _per_date_seven_gate_stats(report: BacktestSummaryReport, dates: List[str]) -> tuple[List[float], List[float]]:
    """Compute per-cutoff win rate (%) and mean log return (%) for pure 7-gate qualified records."""
    win_rates: List[float] = []
    mean_rets: List[float] = []
    for d in dates:
        recs = [r for r in report.records if r.eval_date == d and r.is_statistically_submartingale]
        if recs:
            win_rates.append(float(sum(1 for r in recs if r.is_winner) / len(recs)) * 100.0)
            mean_rets.append(float(np.mean([r.realized_log_return for r in recs])) * 100.0)
        else:
            win_rates.append(0.0)
            mean_rets.append(0.0)
    return win_rates, mean_rets


def _build_backtest_winrate_chart(report: BacktestSummaryReport) -> go.Figure:
    """Plot per-cutoff win rate comparison across All / 7-Gate / Quant-Only / Quant+AI / BROKEN."""
    fig = go.Figure()
    dates = [item.eval_date for item in report.per_date_summary]
    sg_win_rates, _ = _per_date_seven_gate_stats(report, dates)

    fig.add_trace(
        go.Bar(
            name="全樣本 (All)",
            x=dates,
            y=[item.overall_win_rate * 100.0 for item in report.per_date_summary],
            marker_color="#95a5a6",
        )
    )
    fig.add_trace(
        go.Bar(
            name="純 7 大關通過組 (不卡分數)",
            x=dates,
            y=sg_win_rates,
            marker_color="#f39c12",
        )
    )
    fig.add_trace(
        go.Bar(
            name="純量化基準組 (過7關且>=門檻)",
            x=dates,
            y=[item.quant_only_win_rate * 100.0 for item in report.per_date_summary],
            marker_color="#2e86de",
        )
    )
    if report.hybrid_signals > 0:
        fig.add_trace(
            go.Bar(
                name="量化+AI 混合組 (Quant + AI)",
                x=dates,
                y=[item.hybrid_win_rate * 100.0 for item in report.per_date_summary],
                marker_color="#10ac84",
            )
        )
    if report.broken_verdict_signals > 0:
        fig.add_trace(
            go.Bar(
                name="AI 避險攔截組 (BROKEN)",
                x=dates,
                y=[item.broken_verdict_win_rate * 100.0 for item in report.per_date_summary],
                marker_color="#ee5253",
            )
        )

    fig.add_hline(y=50.0, line_dash="dot", line_color="#636e72", annotation_text="50% 基準線")
    fig.update_layout(
        title="各歷史切點 (T0) 樣本外勝率對比",
        xaxis_title="歷史評估切點 T0",
        xaxis_type="category",
        yaxis_title="勝率 (%)",
        yaxis_range=[0, 105],
        barmode="group",
        template="plotly_white",
        height=490,
        margin=dict(t=72, b=175, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.48,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_backtest_return_chart(report: BacktestSummaryReport) -> go.Figure:
    """Plot per-cutoff mean realized out-of-sample log return comparison."""
    fig = go.Figure()
    dates = [item.eval_date for item in report.per_date_summary]
    _, sg_mean_rets = _per_date_seven_gate_stats(report, dates)

    fig.add_trace(
        go.Scatter(
            name="全樣本平均對數報酬",
            x=dates,
            y=[item.mean_realized_log_return * 100.0 for item in report.per_date_summary],
            mode="lines+markers",
            line=dict(color="#95a5a6", dash="dash", width=2),
            hovertemplate="%{y:+.2f}%",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="純 7 大關通過組 (不卡分數)",
            x=dates,
            y=sg_mean_rets,
            mode="lines+markers",
            line=dict(color="#f39c12", width=2.5),
            hovertemplate="%{y:+.2f}%",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="純量化基準組 (過7關且>=門檻)",
            x=dates,
            y=[item.quant_only_mean_log_return * 100.0 for item in report.per_date_summary],
            mode="lines+markers",
            line=dict(color="#2e86de", width=2.5),
            hovertemplate="%{y:+.2f}%",
        )
    )
    if report.hybrid_signals > 0:
        fig.add_trace(
            go.Scatter(
                name="量化+AI 混合組 (Quant + AI)",
                x=dates,
                y=[item.hybrid_mean_log_return * 100.0 for item in report.per_date_summary],
                mode="lines+markers",
                line=dict(color="#10ac84", width=3),
                hovertemplate="%{y:+.2f}%",
            )
        )
    if report.broken_verdict_signals > 0:
        fig.add_trace(
            go.Scatter(
                name="AI 避險攔截組 (BROKEN)",
                x=dates,
                y=[item.broken_verdict_mean_log_return * 100.0 for item in report.per_date_summary],
                mode="lines+markers",
                line=dict(color="#ee5253", dash="dot", width=2.2),
                hovertemplate="%{y:+.2f}%",
            )
        )

    fig.add_hline(y=0.0, line_dash="solid", line_color="#2d3436", line_width=1)
    fig.update_layout(
        title="各歷史切點 (T0) 平均樣本外對數報酬率",
        xaxis_title="歷史評估切點 T0",
        xaxis_type="category",
        yaxis_title="平均對數報酬率 (%)",
        hovermode="x unified",
        hoverlabel=dict(namelength=-1),
        template="plotly_white",
        height=490,
        margin=dict(t=72, b=175, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.48,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_backtest_cumulative_equity_chart(analytics: dict) -> go.Figure:
    """Plot multi-checkpoint compounded cumulative equity curves (Benchmark = All Evaluated = 1.0x)."""
    fig = go.Figure()
    dates = analytics.get("dates", [])
    for strat in analytics.get("strategies", []):
        eq = strat["equity_curve"]
        final_eq = eq[-1] if eq else 1.0
        fig.add_trace(
            go.Scatter(
                name=f"{strat['label']} ({final_eq:.2f}x)",
                x=dates,
                y=eq,
                mode="lines+markers",
                line=dict(
                    color=strat["color"],
                    dash=strat["dash"],
                    width=2.2 if strat["key"] == "all" else 2.8,
                ),
                marker=dict(size=6),
                hovertemplate="累積淨值: %{y:.3f}x",
            )
        )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#94a3b8", line_width=1)
    fig.update_layout(
        title="多策略跨切點累積淨值曲線比較（起點 = 1.00x，虛線＝全市場基準）",
        xaxis_title="歷史評估切點 T0（按時間順序連乘）",
        yaxis_title="累積淨值倍數 (x)",
        xaxis_type="category",
        hovermode="x unified",
        hoverlabel=dict(namelength=-1),
        template="plotly_white",
        height=490,
        margin=dict(t=72, b=175, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.48,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_backtest_dynamic_exposure_chart(analytics: dict) -> go.Figure:
    """Plot multi-checkpoint selection coverage (selected / total universe %) across strategies."""
    fig = go.Figure()
    raw_dates = analytics.get("raw_dates", [])
    for strat in analytics.get("strategies", []):
        exp_pct = [e * 100.0 for e in strat["exposures"]]
        counts = strat["counts"]
        is_bm = strat["key"] == "all"
        fig.add_trace(
            go.Scatter(
                name=strat["label"],
                x=raw_dates,
                y=exp_pct,
                mode="lines+markers",
                fill="tozeroy" if strat["key"] == "quant_only" else None,
                fillcolor="rgba(37, 99, 235, 0.10)" if strat["key"] == "quant_only" else None,
                line=dict(
                    color=strat["color"],
                    dash=strat["dash"],
                    width=2.0 if is_bm else 2.5,
                ),
                customdata=counts,
                hovertemplate="%{x}<br>標的入選比例: %{y:.1f}% (入選 %{customdata} 檔)<extra>"
                + strat["label"]
                + "</extra>",
            )
        )
    fig.update_layout(
        title="多策略標的入選比例變化圖（精選度 ＝ 入選檔數 ÷ 總檔數）",
        xaxis_title="歷史評估切點 T0",
        yaxis_title="標的入選比例 / 精選度 (%)",
        yaxis=dict(range=[-3, 108]),
        xaxis_type="category",
        template="plotly_white",
        height=460,
        margin=dict(t=72, b=170, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.50,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _build_backtest_capital_exposure_chart(analytics: dict) -> go.Figure:
    """Plot Tab-2-style volatility-targeted capital exposure & idle cash ratio across checkpoints."""
    fig = go.Figure()
    raw_dates = analytics.get("raw_dates", [])
    for strat in analytics.get("strategies", []):
        cap_pct = [e * 100.0 for e in strat.get("capital_exposures", [])]
        idle_pct = [max(0.0, 100.0 - x) for x in cap_pct]
        is_bm = strat["key"] == "all"
        fig.add_trace(
            go.Scatter(
                name=strat["label"],
                x=raw_dates,
                y=cap_pct,
                mode="lines+markers",
                fill="tozeroy" if strat["key"] == "quant_only" else None,
                fillcolor="rgba(16, 185, 129, 0.14)" if strat["key"] == "quant_only" else None,
                line=dict(
                    color=strat["color"],
                    dash=strat["dash"],
                    width=2.0 if is_bm else 2.5,
                ),
                customdata=idle_pct,
                hovertemplate="%{x}<br>建議資金投入: %{y:.1f}%<br>閒置現金比例: %{customdata:.1f}%<extra>"
                + strat["label"]
                + "</extra>",
            )
        )
    fig.update_layout(
        title="真實資金動態曝險圖（比照嚴格雙軌 target_vol_weight，100% − 曝險 ＝ 閒置資金）",
        xaxis_title="歷史評估切點 T0",
        yaxis_title="建議資金投入比例 (%)",
        yaxis=dict(range=[-3, 108]),
        xaxis_type="category",
        template="plotly_white",
        height=460,
        margin=dict(t=72, b=170, l=48, r=16),
        xaxis_tickangle=-45,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.50,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    return fig


def _render_live_screening_tab(
    reports: List[FinalStockReport],
    quant_results: List[QuantCheckResult],
) -> None:
    """Render Tab 1: Live Submartingale screening leaderboard, deep dive, and full quant diagnostics."""
    display_quant = quant_results if quant_results else [r.quant for r in reports]
    if not reports and not display_quant:
        st.info("👆 請於上方參數設定區點擊 **「🚀 立即執行線上掃描」** 或 **「📂 載入最近一次歷史報告」** 開始分析。")
        return

    if st.session_state.get("report_source"):
        st.caption(f"資料來源：{st.session_state['report_source']}")

    # 1. Top KPI Summary Cards
    strong_count = sum(1 for r in reports if r.ai_eval.submartingale_verdict == "STRONG")
    passed_quant_count = sum(1 for q in display_quant if q.is_statistically_submartingale)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("掃描標的總數", st.session_state.get("scanned_count", len(display_quant)))
    kpi2.metric("通過量化檢定家數", passed_quant_count)
    kpi3.metric("AI 判定 STRONG 家數", strong_count)
    if reports:
        top_report = reports[0]
        kpi4.metric(
            "最高綜合得分標的",
            f"{top_report.ticker} ({top_report.final_composite_score:.1f})",
        )
    else:
        kpi4.metric("最高綜合得分標的", "無")

    if reports:
        # 2. Submartingale Leaderboard Table
        st.subheader("🏆 Submartingale 潛力股排行榜總表")
        rows = []
        for rank, r in enumerate(reports, start=1):
            rows.append(
                {
                    "排名": rank,
                    "代號": r.ticker,
                    "名稱": r.name,
                    "市場": r.market,
                    "綜合總分": r.final_composite_score,
                    "量化分數": r.quant.quant_score,
                    "AI延續評分 (1-10)": r.ai_eval.drift_continuation_score,
                    "AI判定狀態": VERDICT_BADGES.get(r.ai_eval.submartingale_verdict, r.ai_eval.submartingale_verdict),
                    "年化對數報酬率": r.quant.annualized_log_return,
                    "單尾 p-value": r.quant.p_value,
                    "夏普比率": r.quant.sharpe_ratio,
                    "最大回撤": r.quant.max_drawdown,
                }
            )

        df_board = pd.DataFrame(rows)
        styled_df = (
            df_board.style.map(_style_verdict_column, subset=["AI判定狀態"])
            .format(
                {
                    "綜合總分": "{:.2f}",
                    "量化分數": "{:.2f}",
                    "年化對數報酬率": "{:.2%}",
                    "單尾 p-value": "{:.4f}",
                    "夏普比率": "{:.2f}",
                    "最大回撤": "{:.2%}",
                }
            )
        )
        st.dataframe(styled_df, width="stretch", hide_index=True)

        # 3. Single-Stock Deep Dive Drawer
        st.subheader("🔍 單一標的深度剖析")
        options = [f"{r.ticker} - {r.name} (總分: {r.final_composite_score:.2f})" for r in reports]
        selected_idx = st.selectbox(
            "選擇標的檢視量化漂移圖表與 AI 資訊集推論報告",
            options=range(len(options)),
            format_func=lambda i: options[i],
        )
        selected = reports[selected_idx]
        cached_bundle = _find_cached_bundle_for_ticker(selected.ticker)

        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            fig = _build_drift_cone_figure(selected, cached_bundle)
            st.plotly_chart(fig, width="stretch")

        with col_right:
            verdict_badge = VERDICT_BADGES.get(
                selected.ai_eval.submartingale_verdict,
                selected.ai_eval.submartingale_verdict,
            )
            st.markdown(f"### {selected.ticker} {selected.name} ｜ {verdict_badge}")
            st.markdown(
                f"**綜合總分**：`{selected.final_composite_score:.2f}`　｜　"
                f"**量化分數**：`{selected.quant.quant_score:.2f}`　｜　"
                f"**AI 延續信心**：`{selected.ai_eval.drift_continuation_score}/10`"
            )
            st.info(selected.ai_eval.reasoning_summary)

            st.markdown("#### ✅ 正向基本面催化劑")
            if selected.ai_eval.fundamental_catalysts:
                for item in selected.ai_eval.fundamental_catalysts:
                    st.markdown(f"- {item}")
            else:
                st.markdown("- （無明確基本面催化劑）")

            st.markdown("#### ⚠️ 結構性潛在風險")
            if selected.ai_eval.structural_risks:
                for item in selected.ai_eval.structural_risks:
                    st.markdown(f"- {item}")
            else:
                st.markdown("- （近期無顯著結構性風險揭露）")

            with st.expander("📰 檢視近 30 天基本面體檢、新聞審計與原始資訊集 (F_t)"):
                _render_fundamentals_panel(selected.fundamentals, selected.ai_eval.pillar_scores)
                st.divider()
                if selected.ai_eval.news_audits:
                    st.markdown("##### 🔎 AI 文獻客觀度與情緒雜訊審計 (Fact vs. Opinion Triaging)")
                    _render_news_audit_items(selected.ai_eval.news_audits)
                    st.divider()
                if cached_bundle and cached_bundle.news_snippets:
                    st.markdown("##### 📄 原始新聞完整內容（點擊各篇展開）")
                    _render_collapsible_news_list(cached_bundle.news_snippets)
                elif not selected.ai_eval.news_audits:
                    st.caption("本地快取中尚無此標的之新聞摘要紀錄。")
    else:
        st.warning("本次掃描無標的同時通過所有統計下鞅初篩條件，請展開下方「📑 詳細量化分析結果與逐檔客觀判定報表」檢視各檔淘汰原因。")


def _render_backtest_tab(default_market_code: str, p_value_limit: float) -> None:
    """Render Tab 2: Zero-lookahead point-in-time historical backtesting & ablation analysis."""
    st.subheader("🧪 零前視偏差歷史回測驗證 (Point-in-Time Backtest)")
    st.caption(
        "嚴格切斷所有晚於歷史切點 T0 的價格與新聞數據，並在 AI 模式下啟用實體代號、西元/民國年份與股價盲測遮罩，"
        "驗證 Submartingale 篩選策略在真實樣本外持有期的正漂移與避險表現。"
    )

    cfg_col1, cfg_col2 = st.columns([1.15, 1.0])
    with cfg_col1:
        daily_wl_path = BASE_DIR / "configs" / "daily_watchlist.txt"
        cur_daily_bt = load_watchlist_file(daily_wl_path) if daily_wl_path.exists() else []

        def _on_load_daily_to_bt() -> None:
            if not cur_daily_bt:
                return
            is_tw_pool = all(
                t.upper().endswith((".TW", ".TWO")) or t.isdigit()
                for t in cur_daily_bt
            )
            target_mkt = "TW" if is_tw_pool else "US"
            st.session_state["bt_market_radio"] = "台股 (TW)" if is_tw_pool else "美股 (US)"
            st.session_state[f"bt_watchlist_{target_mkt}"] = ", ".join(cur_daily_bt)

        default_idx = 0 if default_market_code != "US" else 1
        bt_market_label = st.radio(
            "回測目標市場",
            options=["台股 (TW)", "美股 (US)"],
            index=default_idx,
            horizontal=True,
            key="bt_market_radio",
        )
        bt_market = "TW" if bt_market_label == "台股 (TW)" else "US"
        bt_watchlist_text = st.text_area(
            "回測觀察名單 (逗號或換行分隔)",
            value=_load_default_watchlist_str(bt_market),
            height=115,
            key=f"bt_watchlist_{bt_market}",
        )
        st.button(
            "📂 載入每日觀察名單",
            width="stretch",
            disabled=not bool(cur_daily_bt),
            on_click=_on_load_daily_to_bt,
            help="一鍵將 configs/daily_watchlist.txt 目前設定的每日掃描觀察名單帶入回測框，並自動切換至對應市場。",
            key="bt_load_daily_watchlist_btn",
        )
        if cur_daily_bt:
            st.caption(f"📌 目前每日觀察名單（共 {len(cur_daily_bt)} 檔）：`{', '.join(cur_daily_bt)}`")

    with cfg_col2:
        month_end_options = _build_recent_month_end_dates(total_months=36)
        default_1y_dates = month_end_options[-12:]
        if "bt_custom_date_list" not in st.session_state:
            st.session_state["bt_custom_date_list"] = []
        if "bt_eval_dates_select" not in st.session_state:
            st.session_state["bt_eval_dates_select"] = list(default_1y_dates)

        def _on_add_custom_bt_date() -> None:
            picked = st.session_state.get("bt_custom_date_picker")
            if isinstance(picked, date):
                iso = picked.isoformat()
                if iso not in st.session_state["bt_custom_date_list"]:
                    st.session_state["bt_custom_date_list"] = sorted(
                        set(st.session_state["bt_custom_date_list"]) | {iso}
                    )
                cur_sel = list(st.session_state.get("bt_eval_dates_select", []))
                if iso not in cur_sel:
                    st.session_state["bt_eval_dates_select"] = sorted(set(cur_sel) | {iso})

        all_date_options = sorted(set(month_end_options) | set(st.session_state["bt_custom_date_list"]))
        selected_dates = st.multiselect(
            "歷史評估切點 T0（預設為近 1 年每月月底日，可自由增減）",
            options=all_date_options,
            key="bt_eval_dates_select",
        )

        cal_col, add_col = st.columns([2.4, 1.0], vertical_alignment="bottom")
        with cal_col:
            taipei_today = _taipei_today()
            st.date_input(
                "補充自訂切點（日曆點選，避免手打輸入錯誤）",
                value=taipei_today,
                min_value=date(1970, 1, 1),
                max_value=taipei_today,
                key="bt_custom_date_picker",
            )
        with add_col:
            st.button(
                "➕ 加入切點",
                width="stretch",
                on_click=_on_add_custom_bt_date,
                key="bt_add_custom_date_btn",
            )
        st.caption(
            "📅 **最早可追溯切點提示**："
            "① **純量化回測**：已解除最前時間限制（可測 2000 網泡、2008 金融危機等歷史股災），只要該股與基準指數當時已上市滿 1 年（且 `T0 + H` 交易日已發生）即可執行；"
            "② **啟用 AI 盲測（Tavily 新聞）**：官方無硬性上限，但實務上 **美股約 2023 年起、台股約 2024 年起** 歷史新聞索引較完整，"
            "過早期易因抓不到新聞而自動觸發「⚪ 無新聞（中性維持）」。"
        )

        sub_c1, sub_c2, sub_c3 = st.columns(3)
        with sub_c1:
            holding_days = st.number_input(
                "樣本外持有交易日數 (H)",
                min_value=5,
                max_value=252,
                value=21,
                step=1,
                help="預設 21 交易日（約 1 個月），與每月月底切點剛好一期接一期不重疊；並已實扣真實雙邊交易摩擦成本。",
                key="bt_holding_days",
            )
        with sub_c2:
            quant_threshold = st.number_input(
                "基準組量化門檻分數",
                min_value=50.0,
                max_value=90.0,
                value=60.0,
                step=5.0,
                help="實證地板線預設 60 分：僅濾除過 7 大關但分數偏低的擦邊球（<60 分），避免設 70/80 分錯殺大量高潛力贏家。",
                key="bt_quant_threshold",
            )
        with sub_c3:
            bt_max_single_pct = st.number_input(
                "單檔權重上限 (%)",
                min_value=5,
                max_value=100,
                value=25,
                step=5,
                help=(
                    "僅套用於下方「🛡️ 實戰風控加權」與「期內每日分批（解法二）」之淨值、夏普、MDD 與真實資金動態曝險圖"
                    "（即時重算、免重跑回測）；「⚖️ 滿倉等權重」口徑固定以 100% 等權計算報酬，不受此上限影響。"
                ),
                key="bt_max_single_weight_pct",
            )

        c_bt_g1, c_bt_g2 = st.columns([2.0, 1.0], vertical_alignment="bottom")
        use_bt_comp_gate = c_bt_g1.toggle(
            "📊 啟用綜合分數門檻",
            value=True,
            help="量化 50% + 基本面 P1/P3/P4 50%，完全無 AI 干涉、不消耗 Tavily 與 Gemini 額度！於過 7 大關且達量化門檻之標的計算 Point-in-Time『綜合分數』，並在下方淨值曲線與績效表對照成效。",
            key="bt_use_composite_gate",
        )
        bt_comp_th = c_bt_g2.number_input(
            "綜合分數門檻",
            min_value=50.0,
            max_value=90.0,
            value=65.0,
            step=5.0,
            disabled=(not use_bt_comp_gate),
            key="bt_composite_threshold",
        )

        c_bt_sw1, c_bt_sw2 = st.columns([1.2, 1.8], vertical_alignment="center")
        bt_use_cash_sweep = c_bt_sw1.toggle(
            "💵 閒置現金停泊短債",
            value=True,
            help="當期主動持股 >= 2 檔或大盤進入 BEAR 空頭避險時，將未投入之閒置資金停泊於短債 ETF（美股 SGOV / 台股 00864B，已扣 0.10% 來回價差）；關閉則閒置現金保守計 0%（即時切換、免重跑回測）。",
            key="bt_idle_cash_sweep",
        )
        enable_ai_blind = c_bt_sw2.checkbox(
            "啟用 AI 盲測評估 (會呼叫 Tavily 與 Gemini API)",
            value=False,
            key="bt_enable_ai",
        )
        bt_top_n: Optional[int] = None
        if enable_ai_blind:
            bt_top_n = st.slider(
                "單一切點最多送 AI 盲測的標的上限（省 API 用量）",
                min_value=1,
                max_value=20,
                value=10,
                step=1,
                help=(
                    "當某個歷史切點有多檔標的同時通過「7 大關且達量化門檻」時，"
                    "系統會依量化分數由高到低，最多只挑前 N 檔送去呼叫 Tavily 與 Gemini 盲測（控制等待時間與 API 額度）；"
                    "若要所有過關標的都送測，將上限拉高於過關家數即可。"
                ),
                key="bt_top_n",
            )

    run_bt_btn = st.button(
        "🧪 執行零前視偏差歷史回測",
        type="primary",
        width="stretch",
        key="bt_run_btn",
    )
    render_backtest_ai_guide(key_prefix="tab5_bt_guide")

    if run_bt_btn:
        bt_tickers = parse_watchlist_text(bt_watchlist_text)
        eval_dates: List[str] = sorted(set(selected_dates))

        if not bt_tickers:
            st.warning("請輸入至少一檔回測股票代號。")
        elif not eval_dates:
            st.warning("請至少選擇一個歷史評估切點 T0。")
        else:
            bt_progress = st.progress(0.0, text="初始化零前視偏差回測引擎...")

            def _on_bt_progress(pct: float, msg: str) -> None:
                bt_progress.progress(pct, text=msg)

            bt_config = BacktestConfig(
                tickers=bt_tickers,
                market=bt_market,  # type: ignore[arg-type]
                evaluation_dates=sorted(eval_dates),
                holding_days=holding_days,
                enable_ai_blind_test=enable_ai_blind,
                use_fundamental_composite_gate=use_bt_comp_gate,
                fundamental_composite_threshold=float(bt_comp_th),
                quant_score_threshold=quant_threshold,
                significance_level=p_value_limit,
                top_n_per_date=bt_top_n,
            )
            bt_report = run_backtest(bt_config, progress_callback=_on_bt_progress)
            st.session_state["backtest_report"] = bt_report
            st.session_state.pop("bt_daily_sim_result", None)
            st.session_state["backtest_meta"] = {
                "market": bt_market,
                "holding_days": holding_days,
                "quant_threshold": quant_threshold,
                "enable_ai": enable_ai_blind,
                "use_composite_gate": use_bt_comp_gate,
                "composite_threshold": float(bt_comp_th),
                "eval_dates": sorted(eval_dates),
            }
            st.success(f"歷史回測完成！共驗證 {bt_report.total_signals} 筆樣本外交易紀錄。")

    bt_report: Optional[BacktestSummaryReport] = st.session_state.get("backtest_report")
    if bt_report is None:
        st.info("👆 設定觀察名單與歷史切點 T0 後，點擊 **「🧪 執行零前視偏差歷史回測」** 檢視樣本外勝率、平均報酬與避險效果。")
        return

    if bt_report.total_signals == 0:
        st.warning("所選切點與持有期下尚無足夠歷史資料或驗證點 T1 尚未到達，請調整較早的切點日期或縮短持有期 H。")
        return

    meta = st.session_state.get("backtest_meta", {})
    mkt_code = meta.get("market", "-")
    friction_note = "台股實扣手續費+證交稅+滑價 (~0.785%)" if mkt_code == "TW" else "美股實扣雙邊滑價 (~0.10%)"
    use_comp_only = bool(meta.get("use_composite_gate", False)) and not bool(meta.get("enable_ai", False))
    comp_thr = float(meta.get("composite_threshold", 65.0))
    comp_recs = [
        r for r in bt_report.records
        if r.is_statistically_submartingale and r.final_composite_score >= comp_thr
    ]
    comp_count = len(comp_recs)
    comp_win_rate = float(sum(1 for r in comp_recs if r.is_winner) / comp_count) if comp_count > 0 else 0.0
    comp_mean_log_ret = float(np.mean([r.realized_log_return for r in comp_recs])) if comp_count > 0 else 0.0

    ai_mode_text = (
        "AI 盲測 `啟用`"
        if meta.get("enable_ai")
        else (f"0 額度綜合門檻 `>={comp_thr:.0f} (無 AI)`" if use_comp_only else "AI 盲測 `關閉 (純量化)`")
    )
    st.caption(
        f"回測條件：市場 `{mkt_code}` ｜ 持有期 `H={meta.get('holding_days', 21)}` 交易日 ｜ "
        f"交易摩擦 `{friction_note}` ｜ "
        f"量化基準門檻 `>={meta.get('quant_threshold', 60.0):.0f}` ｜ "
        f"{ai_mode_text}"
    )

    # 1. KPI Summary Cards (highlight expected return + win rate + filter impact)
    k1, k2, k3, k4 = st.columns(4)
    all_simple_ret = float(np.exp(bt_report.mean_realized_log_return) - 1.0)
    q_simple_ret = float(np.exp(bt_report.quant_only_mean_log_return) - 1.0)
    comp_simple_ret = float(np.exp(comp_mean_log_ret) - 1.0) if comp_count > 0 else 0.0

    k1.metric(
        "總驗證樣本數",
        f"{bt_report.total_signals} 筆",
        f"整體均報酬 {all_simple_ret:+.2%} ｜ 勝率 {bt_report.overall_win_rate:.1%}",
        delta_color="off",
    )
    k2.metric(
        "純量化基準組・平均淨報酬",
        f"{q_simple_ret:+.2%}",
        f"勝率 {bt_report.quant_only_win_rate:.1%} (n={bt_report.quant_only_signals})",
        delta_color="off",
    )
    if use_comp_only:
        if comp_count > 0:
            ret_delta = comp_simple_ret - q_simple_ret
            k3.metric(
                f"綜合分數組 (>={comp_thr:.0f}) 均報酬",
                f"{comp_simple_ret:+.2%}",
                f"{ret_delta:+.2%} vs 純量化 ｜ 勝率 {comp_win_rate:.1%} (n={comp_count})",
            )
        else:
            k3.metric(f"綜合分數組 (>={comp_thr:.0f}) 均報酬", "N/A", "無達綜合分數門檻樣本")

        # Card 4: Show what the composite gate actually filtered out (instead of dead BROKEN=0 when AI is off)
        q_thr_val = float(meta.get("quant_threshold", 60.0))
        filtered_out_recs = [
            r
            for r in bt_report.records
            if r.is_statistically_submartingale
            and r.quant_score >= q_thr_val
            and r.final_composite_score < comp_thr
        ]
        if filtered_out_recs:
            fo_simple = float(np.exp(float(np.mean([r.realized_log_return for r in filtered_out_recs]))) - 1.0)
            fo_wins = int(sum(1 for r in filtered_out_recs if r.is_winner))
            fo_losses = len(filtered_out_recs) - fo_wins
            k4.metric(
                "綜合門檻剔除樣本",
                f"{len(filtered_out_recs)} 筆",
                f"這 {len(filtered_out_recs)} 筆事後均報酬 {fo_simple:+.2%}（{fo_wins} 漲 / {fo_losses} 跌）",
                delta_color="off",
            )
        else:
            k4.metric("綜合門檻剔除樣本", "0 筆", "所有量化達標股皆通過綜合門檻", delta_color="off")
    else:
        if bt_report.hybrid_signals > 0:
            h_simple_ret = float(np.exp(bt_report.hybrid_mean_log_return) - 1.0)
            ret_delta = h_simple_ret - q_simple_ret
            k3.metric(
                "量化+AI 混合組・均報酬",
                f"{h_simple_ret:+.2%}",
                f"{ret_delta:+.2%} vs 純量化 ｜ 勝率 {bt_report.hybrid_win_rate:.1%} (n={bt_report.hybrid_signals})",
            )
        else:
            k3.metric("量化+AI 混合組・均報酬", "N/A", "尚未啟用 AI 盲測或無通過樣本")

        if bt_report.broken_verdict_signals > 0:
            k4.metric(
                "BROKEN 避險攔截勝率",
                f"{bt_report.broken_verdict_win_rate:.1%}",
                f"攔截 {bt_report.broken_verdict_signals} 筆 | 報酬 {bt_report.broken_verdict_mean_log_return:+.2%}",
                delta_color="inverse",
            )
        else:
            k4.metric("BROKEN 避險攔截組", "0 筆", "無觸發結構性破壞攔截")

    # 2. Ablation Comparison Table
    st.subheader("📊 對照組績效比較表 (Ablation Comparison)")
    # Compute pure 7-gate pass group (matching Tab 1 Live Screening & Tab 2 Strict Walk-Forward)
    seven_gate_recs = [r for r in bt_report.records if r.is_statistically_submartingale]
    sg_count = len(seven_gate_recs)
    sg_win_rate = (
        float(sum(1 for r in seven_gate_recs if r.is_winner) / sg_count) if sg_count > 0 else 0.0
    )
    sg_mean_log_ret = (
        float(np.mean([r.realized_log_return for r in seven_gate_recs])) if sg_count > 0 else 0.0
    )

    ablation_rows = [
        {
            "分組": "全市場樣本 (All Evaluated)",
            "樣本數": bt_report.total_signals,
            "勝率 (S_T1 > S_T0)": bt_report.overall_win_rate,
            "平均樣本外對數報酬": bt_report.mean_realized_log_return,
            "等效簡單報酬率": float(np.exp(bt_report.mean_realized_log_return) - 1.0),
        },
        {
            "分組": "純 7 大關通過組 (不卡分數，對應關閉綜合分數時標準)",
            "樣本數": sg_count,
            "勝率 (S_T1 > S_T0)": sg_win_rate,
            "平均樣本外對數報酬": sg_mean_log_ret,
            "等效簡單報酬率": float(np.exp(sg_mean_log_ret) - 1.0) if sg_count > 0 else 0.0,
        },
        {
            "分組": f"純量化基準組 (過 7 大關且 >= {meta.get('quant_threshold', 60.0):.0f})",
            "樣本數": bt_report.quant_only_signals,
            "勝率 (S_T1 > S_T0)": bt_report.quant_only_win_rate,
            "平均樣本外對數報酬": bt_report.quant_only_mean_log_return,
            "等效簡單報酬率": float(np.exp(bt_report.quant_only_mean_log_return) - 1.0),
        },
        {
            "分組": f"綜合分數組 (無 AI，過 7 大關且 >= {comp_thr:.0f})"
            if use_comp_only
            else "量化＋AI 混合組 (Quant + AI Filter)",
            "樣本數": comp_count if use_comp_only else bt_report.hybrid_signals,
            "勝率 (S_T1 > S_T0)": comp_win_rate if use_comp_only else bt_report.hybrid_win_rate,
            "平均樣本外對數報酬": comp_mean_log_ret if use_comp_only else bt_report.hybrid_mean_log_return,
            "等效簡單報酬率": (
                float(np.exp(comp_mean_log_ret) - 1.0) if comp_count > 0 else 0.0
            )
            if use_comp_only
            else float(np.exp(bt_report.hybrid_mean_log_return) - 1.0),
        },
        {
            "分組": "AI 判定 STRONG 子集合",
            "樣本數": bt_report.strong_verdict_signals,
            "勝率 (S_T1 > S_T0)": bt_report.strong_verdict_win_rate,
            "平均樣本外對數報酬": bt_report.strong_verdict_mean_log_return,
            "等效簡單報酬率": float(np.exp(bt_report.strong_verdict_mean_log_return) - 1.0),
        },
        {
            "分組": "AI 判定 BROKEN 避險攔截組",
            "樣本數": bt_report.broken_verdict_signals,
            "勝率 (S_T1 > S_T0)": bt_report.broken_verdict_win_rate,
            "平均樣本外對數報酬": bt_report.broken_verdict_mean_log_return,
            "等效簡單報酬率": float(np.exp(bt_report.broken_verdict_mean_log_return) - 1.0),
        },
    ]
    ablation_df = pd.DataFrame(ablation_rows)
    st.dataframe(
        ablation_df.style.format(
            {
                "勝率 (S_T1 > S_T0)": "{:.2%}",
                "平均樣本外對數報酬": "{:+.2%}",
                "等效簡單報酬率": "{:+.2%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # 3. Per-Date Visualization Charts
    if bt_report.per_date_summary:
        ch_left, ch_right = st.columns(2)
        with ch_left:
            st.plotly_chart(_build_backtest_winrate_chart(bt_report), width="stretch")
        with ch_right:
            st.plotly_chart(_build_backtest_return_chart(bt_report), width="stretch")

        # 3.5 Multi-Checkpoint Cumulative Equity, Dynamic Exposure & Walk-Forward-Style Risk Table
        st.subheader("📈 多策略累積淨值曲線、標的入選比例與進階風控分析（以全市場樣本為基準）")
        bt_sizing_mode = st.segmented_control(
            "投資組合倉位計算口徑（即時切換、免重跑回測）",
            options=["vol_regime", "equal_weight"],
            default="vol_regime",
            format_func=lambda m: (
                "🛡️ 實戰風控加權（波動率權重 ＋ 大盤體制降倉，對齊 Tab 1 / Tab 2）"
                if m == "vol_regime"
                else "⚖️ 滿倉等權重（純測橫截面選股力，不控倉位）"
            ),
            key="bt_portfolio_sizing_mode",
        ) or "vol_regime"

        bt_mkt_str = str(meta.get("market", "TW"))
        bt_mkt_typed: MarketType = "TW" if bt_mkt_str == "TW" else "US"
        bt_cutoffs_sorted = sorted({r.eval_date for r in bt_report.records})
        regime_mult_map: Optional[Dict[str, float]] = None
        regime_lbl_map: Dict[str, str] = {}
        if bt_sizing_mode == "vol_regime" and bt_cutoffs_sorted:
            regime_mult_map, regime_lbl_map = _compute_cutoff_regime_multipliers(bt_mkt_str, bt_cutoffs_sorted)

        analytics = compute_checkpoint_portfolio_analytics(
            records=bt_report.records,
            quant_score_threshold=float(meta.get("quant_threshold", 60.0)),
            holding_days=int(meta.get("holding_days", 21)),
            market=bt_mkt_typed,
            sizing_mode=bt_sizing_mode,
            regime_multipliers_by_date=regime_mult_map,
            max_single_weight=float(bt_max_single_pct) / 100.0,
            composite_score_threshold=float(meta.get("composite_threshold", 65.0)),
            idle_cash_sweep=bool(bt_use_cash_sweep),
            use_composite_gate=bool(meta.get("use_composite_gate", False)),
        )
        if analytics.get("strategies"):
            if bt_sizing_mode == "vol_regime":
                bull_n = sum(1 for v in regime_lbl_map.values() if v == "BULL")
                side_n = sum(1 for v in regime_lbl_map.values() if v == "SIDEWAYS")
                bear_n = sum(1 for v in regime_lbl_map.values() if v == "BEAR")
                sw_etf_bt = "00864B" if bt_mkt_str == "TW" else "SGOV"
                cash_desc = (
                    f"當期持股 >= 2 檔或 BEAR 空頭時，未投入資金停泊 `{sw_etf_bt}` 短債領息（扣 `0.10%` 價差）；"
                    if bt_use_cash_sweep
                    else "未投入資金保留為現金（保守計息 `0%`）；"
                )
                st.caption(
                    f"🛡️ **實戰風控加權口徑（單檔上限 `{bt_max_single_pct}%`）**：各切點依過關股之 `min({bt_max_single_pct}%, 13% / EWMA波動)` 配置倉位，"
                    f"並嚴格套用當下大盤體制總預算上限（本期共 `BULL 100%` **{bull_n}** 期 / `SIDEWAYS 50%` **{side_n}** 期 / `BEAR 0%` **{bear_n}** 期），"
                    f"{cash_desc}全市場基準維持 `100%` 等權對照。"
                )
            else:
                st.caption(
                    "⚖️ **滿倉等權重口徑**：各切點只要有標的過關（n≥1），即以 `100%` 資金等權重投入當期入選標的並依序連乘為累積淨值（起點 `1.00x`）；"
                    "僅當某切點無標的過關（n=0）時才空手避險（報酬 `0%`），適合純粹衡量選股能力。"
                )
            st.plotly_chart(_build_backtest_cumulative_equity_chart(analytics), width="stretch")
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.plotly_chart(_build_backtest_dynamic_exposure_chart(analytics), width="stretch")
            with exp_col2:
                st.plotly_chart(_build_backtest_capital_exposure_chart(analytics), width="stretch")

            def _fmt_ratio(val: Optional[float]) -> str:
                if val is None:
                    return "N/A"
                if np.isinf(val):
                    return "∞ (無虧損單)"
                return f"{val:.2f}"

            def _fmt_sharpe(val: Optional[float], diff: Optional[float], is_bm: bool) -> str:
                if val is None:
                    return "N/A (需≥2切點)"
                if is_bm or diff is None:
                    return f"{val:.2f} (基準)"
                return f"{val:.2f} ({diff:+.2f})"

            def _fmt_mdd(val: float, diff: float, is_bm: bool) -> str:
                if is_bm:
                    return f"{val:.2%} (基準)"
                return f"{val:.2%} ({diff:+.2%})"

            def _fmt_calmar(val: Optional[float], diff: Optional[float], is_bm: bool) -> str:
                if val is None:
                    return "N/A"
                if np.isinf(val):
                    return "∞ (零回撤)"
                if is_bm:
                    return f"{val:.2f} (基準)"
                if diff is None:
                    return f"{val:.2f}"
                return f"{val:.2f} ({diff:+.2f})"

            risk_rows = []
            for s in analytics["strategies"]:
                is_bm = s["key"] == "all"
                risk_rows.append(
                    {
                        "策略分組": s["label"],
                        "總交易筆數": s["total_trades"],
                        "累積總報酬": f"{s['cumulative_return']:+.2%}",
                        "年化報酬 TWR (vs基準)": f"{s.get('cagr', 0.0):+.2%} (基準)"
                        if is_bm
                        else f"{s.get('cagr', 0.0):+.2%} ({s.get('cagr_vs_benchmark', 0.0):+.2%})",
                        "超額總報酬 (vs基準)": "基準 (0.00%)"
                        if is_bm
                        else f"{s['excess_cumulative_return']:+.2%}",
                        "策略夏普 (vs基準)": _fmt_sharpe(s["sharpe"], s["sharpe_vs_benchmark"], is_bm),
                        "策略 MDD (vs基準)": _fmt_mdd(s["mdd"], s["mdd_vs_benchmark"], is_bm),
                        "報酬回撤比 (Calmar)": _fmt_calmar(
                            s.get("calmar_ratio"), s.get("calmar_vs_benchmark"), is_bm
                        ),
                        "交易勝率": f"{s['win_rate']:.2%}",
                        "盈虧比 (Payoff)": _fmt_ratio(s["payoff_ratio"]),
                        "獲利因子 (PF)": _fmt_ratio(s["profit_factor"]),
                        "平均入選比例 (精選度)": f"{s['avg_exposure']:.1%}",
                        "平均資金曝險 (閒置現金)": f"{s['avg_capital_exposure']:.1%} (閒置 {s['avg_idle_cash']:.1%})",
                        "空手避險期數": f"{s['cash_checkpoints']} / {s['num_checkpoints']}",
                        "切點勝過基準率": "—"
                        if s["beat_benchmark_rate"] is None
                        else f"{s['beat_benchmark_rate']:.1%}",
                        "資訊比率 (IR)": "—"
                        if is_bm
                        else ("N/A" if s["information_ratio"] is None else f"{s['information_ratio']:+.2f}"),
                    }
                )
            st.dataframe(pd.DataFrame(risk_rows), width="stretch", hide_index=True)

            # 3.6 Intra-Period Daily Staggered-Entry Simulation (Simulates Tab 1 Daily Scanning)
            with st.container(border=True):
                st.markdown("#### 📅 期內每日逐日分批進場實戰模擬（模擬 Tab 1 每日掃描・解法二）")
                st.caption(
                    "在每個「切點 T0 ～ T0+H」區間內**逐日掃描**觀察名單：每當有**尚未買過的新標的**通過門檻，"
                    "立即依下方「單檔權重上限」與當期剩餘預算分批進場，並**每筆皆各自實抱滿 H 個交易日（進場日 + H）才出場結算**；"
                    "同期間已買過的標的絕不重複加碼，當期預算用完後後續過關標的自動略過。可直接與上方「僅 T0 單日買進」公平比較真實績效！"
                )
                sc1, sc2, sc3 = st.columns([1.0, 1.2, 1.1], vertical_alignment="bottom")
                daily_cap_pct = sc1.number_input(
                    "期內分批・單檔權重上限 (%)",
                    min_value=5,
                    max_value=100,
                    value=int(bt_max_single_pct),
                    step=5,
                    key="bt_daily_max_single_pct",
                )
                daily_use_regime = sc2.toggle(
                    "套用每日大盤體制風險預算上限（BULL 100% / SIDEWAYS 50% / BEAR 0%）",
                    value=True,
                    key="bt_daily_use_regime",
                )
                run_daily_sim_btn = sc3.button(
                    "▶️ 執行期內每日分批實戰模擬",
                    width="stretch",
                    key="btn_run_bt_daily_sim",
                )

                if run_daily_sim_btn:
                    bt_tickers_used = sorted({r.ticker for r in bt_report.records})
                    daily_progress = st.progress(0.0, text="初始化期內每日逐日分批進場模擬引擎...")

                    def _on_daily_progress(pct: float, msg: str) -> None:
                        daily_progress.progress(pct, text=msg)

                    daily_sim_res = simulate_intra_period_daily_entries(
                        tickers=bt_tickers_used,
                        market=bt_mkt_str,  # type: ignore[arg-type]
                        evaluation_dates=bt_cutoffs_sorted,
                        holding_days=int(meta.get("holding_days", 21)),
                        max_single_weight=float(daily_cap_pct) / 100.0,
                        quant_score_threshold=float(meta.get("quant_threshold", 60.0)),
                        significance_level=float(p_value_limit),
                        use_regime_filter=bool(daily_use_regime),
                        use_composite_gate=bool(meta.get("use_composite_gate", False)),
                        composite_score_threshold=float(meta.get("composite_threshold", 65.0)),
                        idle_cash_sweep=bool(bt_use_cash_sweep),
                        progress_callback=_on_daily_progress,
                    )
                    daily_progress.empty()
                    st.session_state["bt_daily_sim_result"] = daily_sim_res

                daily_sim = st.session_state.get("bt_daily_sim_result")
                if daily_sim and daily_sim.get("strategies"):
                    # Overlay comparison chart: Benchmark + ALL Single-Day Cutoff strategies + ALL Daily Staggered strategies
                    fig_cmp = go.Figure()
                    mode_tag = f"上限 {bt_max_single_pct}%" if bt_sizing_mode == "vol_regime" else "滿倉等權"
                    q_thr_lbl = f"{float(meta.get('quant_threshold', 60.0)):.0f}"
                    c_thr_lbl = f"{float(meta.get('composite_threshold', 65.0)):.0f}"
                    single_day_meta = {
                        "seven_gate": (f"🎯 單日切點進場 (僅 T0 買)・純 7 大關 ({mode_tag})", "#f59e0b", "dash"),
                        "quant_only": (f"🎯 單日切點進場 (僅 T0 買)・過 7 大關且 >= {q_thr_lbl} ({mode_tag})", "#2563eb", "dash"),
                        "composite_no_ai": (f"🎯 單日切點進場 (僅 T0 買)・綜合分數 >= {c_thr_lbl} ({mode_tag})", "#ec4899", "dash"),
                        "hybrid": (f"🎯 單日切點進場 (僅 T0 買)・量化+AI 混合組 ({mode_tag})", "#ec4899", "dash"),
                    }
                    single_day_rows = []
                    for s in analytics["strategies"]:
                        s_k = s["key"]
                        if s_k == "all":
                            fig_cmp.add_trace(
                                go.Scatter(
                                    x=analytics["dates"],
                                    y=s["equity_curve"],
                                    mode="lines+markers",
                                    name=f"{s['label']}（{s['equity_curve'][-1]:.2f}x）",
                                    line=dict(color=s["color"], width=2.0, dash=s["dash"]),
                                )
                            )
                        elif s_k in single_day_meta:
                            sd_label, sd_color, sd_dash = single_day_meta[s_k]
                            fig_cmp.add_trace(
                                go.Scatter(
                                    x=analytics["dates"],
                                    y=s["equity_curve"],
                                    mode="lines+markers",
                                    name=f"{sd_label}（{s['equity_curve'][-1]:.2f}x）",
                                    line=dict(color=sd_color, width=2.0, dash=sd_dash),
                                )
                            )
                            single_day_rows.append(
                                {
                                    "策略模式": sd_label,
                                    "期內總進場筆數": s["total_trades"],
                                    "預算用盡略過次數": "—",
                                    "累積總報酬": f"{s['cumulative_return']:+.2%}",
                                    "年化報酬 TWR": f"{s.get('cagr', 0.0):+.2%}",
                                    "策略夏普": "N/A" if s["sharpe"] is None else f"{s['sharpe']:.2f}",
                                    "策略 MDD": f"{s['mdd']:.2%}",
                                    "Calmar": _fmt_calmar(s.get("calmar_ratio"), None, True).replace(" (基準)", ""),
                                    "交易勝率": f"{s['win_rate']:.2%}",
                                    "盈虧比": _fmt_ratio(s["payoff_ratio"]),
                                    "獲利因子 (PF)": _fmt_ratio(s["profit_factor"]),
                                    "平均資金動用率": f"{s['avg_capital_exposure']:.1%} (閒置 {s['avg_idle_cash']:.1%})",
                                }
                            )
                    for ds in daily_sim["strategies"]:
                        fig_cmp.add_trace(
                            go.Scatter(
                                x=daily_sim["dates"],
                                y=ds["equity_curve"],
                                mode="lines+markers",
                                name=f"{ds['label']}（{ds['equity_curve'][-1]:.2f}x）",
                                line=dict(color=ds["color"], width=2.8, dash=ds["dash"]),
                            )
                        )
                    fig_cmp.update_layout(
                        title=dict(
                            text="單日切點進場 vs. 期內每日逐日分批進場 — 累積淨值對照（起點 = 1.00x）",
                            x=0.0,
                            xanchor="left",
                        ),
                        xaxis_title="歷史評估期別 T0",
                        yaxis_title="累積淨值倍數 (x)",
                        hovermode="x unified",
                        template="plotly_white",
                        height=620,
                        margin=dict(t=72, r=16, b=240, l=52),
                        xaxis_tickangle=-45,
                        legend=dict(
                            orientation="v",
                            yanchor="top",
                            y=-0.42,
                            xanchor="left",
                            x=0.0,
                            bgcolor="rgba(255, 255, 255, 0.94)",
                            bordercolor="#cbd5e1",
                            borderwidth=1,
                            font=dict(size=11),
                        ),
                    )
                    st.plotly_chart(
                        fig_cmp,
                        width="stretch",
                        alt="全市場基準、單日切點進場（3 策略）與期內每日分批進場（3 策略）之累積淨值比較曲線",
                    )

                    sim_rows = list(single_day_rows)
                    for ds in daily_sim["strategies"]:
                        sim_rows.append(
                            {
                                "策略模式": ds["label"],
                                "期內總進場筆數": ds["total_trades"],
                                "預算用盡略過次數": str(ds["skipped_budget_count"]),
                                "累積總報酬": f"{ds['cumulative_return']:+.2%}",
                                "年化報酬 TWR": f"{ds['cagr']:+.2%}",
                                "策略夏普": "N/A" if ds["sharpe"] is None else f"{ds['sharpe']:.2f}",
                                "策略 MDD": f"{ds['mdd']:.2%}",
                                "Calmar": _fmt_calmar(ds.get("calmar_ratio"), None, True).replace(" (基準)", ""),
                                "交易勝率": f"{ds['win_rate']:.2%}",
                                "盈虧比": _fmt_ratio(ds["payoff_ratio"]),
                                "獲利因子 (PF)": _fmt_ratio(ds["profit_factor"]),
                                "平均資金動用率": f"{ds['avg_capital_exposure']:.1%} (閒置 {ds['avg_idle_cash']:.1%})",
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(sim_rows),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "策略模式": st.column_config.TextColumn("策略模式", width="medium"),
                        },
                        alt="單日切點進場與期內每日分批進場完整績效、資金動用率與風險指標對照表",
                    )

                    if daily_sim.get("entries") or daily_sim.get("entries_quant") or daily_sim.get("entries_composite"):
                        e_7g = daily_sim.get("entries", [])
                        e_q = daily_sim.get("entries_quant", [])
                        e_c = daily_sim.get("entries_composite", [])
                        comp_hdr = f" / 綜合分數 {len(e_c)} 筆" if e_c else ""
                        with st.expander(
                            f"展開檢視「期內每日分批」逐筆進場明細對照（純 7 大關 {len(e_7g)} 筆 / 過 7 大關且 >= 60 {len(e_q)} 筆{comp_hdr}）",
                            expanded=False,
                        ):
                            def _render_dt_df(rows_list: List[Dict[str, Any]], alt_label: str) -> None:
                                df_tmp = pd.DataFrame(rows_list)
                                for col_name, fmt_s in [
                                    ("量化分", "{:.1f}"),
                                    ("綜合分數", "{:.1f}"),
                                    ("配置權重", "{:.1%}"),
                                    ("進場價", "{:.2f}"),
                                    ("出場結算價", "{:.2f}"),
                                    ("扣摩擦淨報酬", "{:+.2%}"),
                                    ("樣本外對數報酬", "{:+.2%}"),
                                ]:
                                    if col_name in df_tmp.columns:
                                        df_tmp[col_name] = df_tmp[col_name].map(
                                            lambda v, f=fmt_s: "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f.format(v)
                                        )
                                st.dataframe(df_tmp, width="stretch", hide_index=True, alt=alt_label)

                            tab_labels = [
                                f"純 7 大關明細 ({len(e_7g)} 筆)",
                                f"過 7 大關且 >= 60 明細 ({len(e_q)} 筆)",
                            ]
                            if e_c:
                                tab_labels.append(
                                    f"綜合分數 >= {float(meta.get('composite_threshold', 65.0)):.0f} 明細 ({len(e_c)} 筆)"
                                )
                            entry_tabs = st.tabs(tab_labels)
                            with entry_tabs[0]:
                                if e_7g:
                                    _render_dt_df(e_7g, "期內每日分批純7大關逐筆進場明細")
                            with entry_tabs[1]:
                                if e_q:
                                    _render_dt_df(e_q, "期內每日分批過7大關且達量化門檻逐筆進場明細")
                            if e_c and len(entry_tabs) >= 3:
                                with entry_tabs[2]:
                                    _render_dt_df(e_c, "期內每日分批0額度綜合分數逐筆進場明細")

    # 4. Individual Trade Records Table (Collapsible + Scrollable + 4 Strategy Sub-Tabs)
    st.subheader("📋 歷史切點樣本外驗證明細（單日切點進場）")
    q_thr_bt = float(meta.get("quant_threshold", 60.0))
    c_thr_bt = float(meta.get("composite_threshold", 65.0))
    available_dates = sorted({r.eval_date for r in bt_report.records})

    def _rec_to_row(rec: Any, v_disp: str) -> Dict[str, Any]:
        return {
            "切點 T0": rec.eval_date,
            "結算日 T1": rec.exit_date,
            "代號": rec.ticker,
            "名稱": rec.name,
            "T0 還原價": rec.price_at_t0,
            "T1 還原價": rec.price_at_t1,
            "扣摩擦淨報酬": float(np.exp(rec.realized_log_return) - 1.0),
            "樣本外對數報酬": rec.realized_log_return,
            "是否正報酬": "✅ 勝" if rec.is_winner else "❌ 負",
            "通過 7 大關": "✅ 通過" if rec.is_statistically_submartingale else "❌ 未通過",
            "量化分數": rec.quant_score,
            "綜合分數": rec.final_composite_score,
            "評估狀態": v_disp,
            "AI 讀到的新聞篇數": rec.news_count,
            "判斷理由": rec.ai_reasoning or "—",
        }

    def _resolve_verdict(rec: Any) -> tuple[str, str]:
        if rec.ai_verdict:
            return rec.ai_verdict, VERDICT_BADGES.get(rec.ai_verdict, rec.ai_verdict)
        if rec.ai_reasoning.startswith("0 額度綜合分數"):
            return "0 額度綜合 (無 AI)", "📊 0 額度綜合 (無 AI)"
        if rec.ai_reasoning.startswith("AI 評估服務暫時無法回應"):
            return "AI 降級 (維持量化)", "⚠️ AI 降級 (維持量化)"
        if rec.ai_reasoning:
            return "無新聞 (中性維持)", "⚪ 無新聞 (中性維持)"
        return "未啟用 AI", "—"

    all_rec_total = len(bt_report.records)
    sg_rec_total = sum(1 for r in bt_report.records if r.is_statistically_submartingale)
    q_rec_total = sum(
        1 for r in bt_report.records if r.is_statistically_submartingale and r.quant_score >= q_thr_bt
    )
    if use_comp_only:
        c_rec_total = sum(
            1
            for r in bt_report.records
            if r.is_statistically_submartingale
            and r.quant_score >= q_thr_bt
            and r.final_composite_score >= c_thr_bt
        )
        c_tab_prefix = f"綜合分數 >= {c_thr_bt:.0f}"
    else:
        c_rec_total = sum(
            1
            for r in bt_report.records
            if r.is_statistically_submartingale
            and (r.ai_verdict is not None or bool(r.ai_reasoning))
            and r.final_composite_score >= q_thr_bt
            and r.ai_verdict != "BROKEN"
        )
        c_tab_prefix = "量化+AI 混合組"

    filtered_records = []
    with st.expander(
        f"展開檢視「單日切點進場」樣本外驗證明細對照（全樣本 {all_rec_total} 筆 / 純 7 大關 {sg_rec_total} 筆 / "
        f"過 7 大關且 >= {q_thr_bt:.0f} {q_rec_total} 筆 / {c_tab_prefix} {c_rec_total} 筆）",
        expanded=False,
    ):
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            date_filter = st.multiselect(
                "依切點 T0 篩選",
                options=available_dates,
                default=available_dates,
                key="bt_table_date_filter",
            )
        with filter_col2:
            verdict_filter = st.multiselect(
                "依評估／AI 判定狀態篩選",
                options=["STRONG", "MODERATE", "NEUTRAL", "WEAK", "BROKEN", "0 額度綜合 (無 AI)", "無新聞 (中性維持)", "AI 降級 (維持量化)", "未啟用 AI"],
                default=["STRONG", "MODERATE", "NEUTRAL", "WEAK", "BROKEN", "0 額度綜合 (無 AI)", "無新聞 (中性維持)", "AI 降級 (維持量化)", "未啟用 AI"],
                key="bt_table_verdict_filter_v2",
            )

        rows_all: List[Dict[str, Any]] = []
        rows_sg: List[Dict[str, Any]] = []
        rows_q: List[Dict[str, Any]] = []
        rows_c: List[Dict[str, Any]] = []

        for rec in bt_report.records:
            v_key, v_disp = _resolve_verdict(rec)
            if rec.eval_date not in date_filter or v_key not in verdict_filter:
                continue
            filtered_records.append((rec, v_disp))
            row = _rec_to_row(rec, v_disp)
            rows_all.append(row)
            if rec.is_statistically_submartingale:
                rows_sg.append(row)
                if rec.quant_score >= q_thr_bt:
                    rows_q.append(row)
                    if use_comp_only:
                        if rec.final_composite_score >= c_thr_bt:
                            rows_c.append(row)
                    else:
                        if (
                            (rec.ai_verdict is not None or bool(rec.ai_reasoning))
                            and rec.final_composite_score >= q_thr_bt
                            and rec.ai_verdict != "BROKEN"
                        ):
                            rows_c.append(row)

        sweep_map = analytics.get("sweep_entries_by_key", {}) if isinstance(analytics, dict) else {}

        def _sweep_to_row(sw: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "切點 T0": sw["eval_date"],
                "結算日 T1": sw["exit_date"],
                "代號": sw["ticker"],
                "名稱": sw["name"],
                "T0 還原價": float("nan"),
                "T1 還原價": float("nan"),
                "扣摩擦淨報酬": sw["net_return"],
                "樣本外對數報酬": sw["log_return"],
                "是否正報酬": "✅ 領息" if sw["net_return"] > 0.0 else "—",
                "通過 7 大關": "💵 短債停泊",
                "量化分數": float("nan"),
                "綜合分數": float("nan"),
                "評估狀態": f"💵 短債停泊 ({sw['idle_weight']:.0%})",
                "AI 讀到的新聞篇數": 0,
                "判斷理由": sw["reason"],
            }

        c_sweep_key = "composite_no_ai" if use_comp_only else "hybrid"
        for target_rows, sw_key in [
            (rows_sg, "seven_gate"),
            (rows_q, "quant_only"),
            (rows_c, c_sweep_key),
        ]:
            for sw in sweep_map.get(sw_key, []):
                if sw["eval_date"] in date_filter:
                    target_rows.append(_sweep_to_row(sw))
            target_rows.sort(key=lambda r: (str(r.get("切點 T0", "")), str(r.get("代號", ""))))

        def _fmt_opt(fmt_str: str):
            return lambda v: "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else fmt_str.format(v)

        bt_df_fmt: Dict[Any, Any] = {
            "T0 還原價": _fmt_opt("{:.2f}"),
            "T1 還原價": _fmt_opt("{:.2f}"),
            "扣摩擦淨報酬": _fmt_opt("{:+.2%}"),
            "樣本外對數報酬": _fmt_opt("{:+.2%}"),
            "量化分數": _fmt_opt("{:.2f}"),
            "綜合分數": _fmt_opt("{:.2f}"),
        }
        sd_tabs = st.tabs(
            [
                f"1. 全樣本策略 ({len(rows_all)} 筆)",
                f"2. 純 7 大關策略 ({len(rows_sg)} 筆)",
                f"3. 過 7 大關且 >= {q_thr_bt:.0f} ({len(rows_q)} 筆)",
                f"4. {c_tab_prefix} ({len(rows_c)} 筆)",
            ]
        )
        for tab_obj, sub_rows, alt_txt in [
            (sd_tabs[0], rows_all, "單日切點進場全樣本驗證明細"),
            (sd_tabs[1], rows_sg, "單日切點進場純7大關驗證明細"),
            (sd_tabs[2], rows_q, "單日切點進場過7大關且達量化門檻驗證明細"),
            (sd_tabs[3], rows_c, "單日切點進場綜合分數策略驗證明細"),
        ]:
            with tab_obj:
                if sub_rows:
                    df_sd = pd.DataFrame(sub_rows)
                    for col_name, fmt_s in [
                        ("T0 還原價", "{:.2f}"),
                        ("T1 還原價", "{:.2f}"),
                        ("扣摩擦淨報酬", "{:+.2%}"),
                        ("樣本外對數報酬", "{:+.2%}"),
                        ("量化分數", "{:.2f}"),
                        ("綜合分數", "{:.2f}"),
                    ]:
                        if col_name in df_sd.columns:
                            df_sd[col_name] = df_sd[col_name].map(
                                lambda v, f=fmt_s: "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f.format(v)
                            )
                    st.dataframe(
                        df_sd,
                        width="stretch",
                        hide_index=True,
                        height=420,
                        alt=alt_txt,
                    )
                else:
                    st.info("目前篩選條件下無符合此策略之交易明細。")

    if filtered_records:

        # Transparent AI blind-test evidence drawer (news count, masked snippets, reasoning)
        ai_evidence_records = [
            (rec, v_disp)
            for rec, v_disp in filtered_records
            if rec.ai_verdict is not None or rec.ai_reasoning or rec.news_snippets_preview
        ]
        if ai_evidence_records:
            with st.expander(
                f"📰 檢視 AI 盲測新聞證據與判斷理由明細（共 {len(ai_evidence_records)} 筆）",
                expanded=False,
            ):
                for rec, v_disp in ai_evidence_records:
                    st.markdown(
                        f"**[{rec.eval_date}] {rec.ticker} ({rec.name})** ｜ "
                        f"AI 判定：{v_disp} ｜ "
                        f"AI 讀到的新聞篇數：`{rec.news_count}` 篇 ｜ "
                        f"量化 `{rec.quant_score:.2f}` → 綜合 `{rec.final_composite_score:.2f}`"
                    )
                    st.markdown(f"- **AI 判斷理由**：{rec.ai_reasoning or '（無）'}")
                    _render_fundamentals_panel(rec.fundamentals, rec.pillar_scores)
                    if rec.news_audits:
                        st.markdown("- **文獻客觀度審計 (Fact vs. Opinion Triaging)**：")
                        _render_news_audit_items(rec.news_audits)
                    st.markdown("- **遮罩後新聞完整內容（AI 實際讀取版本，點擊各篇展開）**：")
                    if rec.news_snippets_preview:
                        _render_collapsible_news_list(rec.news_snippets_preview)
                    else:
                        st.caption("  （此歷史切點無有效公開新聞，已啟用無新聞中性防呆機制）")
                    st.divider()
    else:
        st.info("目前篩選條件下無對應交易明細。")


def _inject_mobile_rwd_css() -> None:
    """Inject lightweight responsive CSS so Streamlit layout stays clean and readable on phones."""
    st.markdown(
        """
<style>
/* Scrollable tab bar on narrow screens so tab titles never wrap into broken vertical stacks */
div[data-testid="stTabs"] div[role="tablist"] {
    overflow-x: auto;
    flex-wrap: nowrap;
    scrollbar-width: thin;
    -webkit-overflow-scrolling: touch;
}
div[data-testid="stTabs"] button[role="tab"] {
    white-space: nowrap;
    flex-shrink: 0;
}
/* Ensure wide st.table & markdown tables scroll cleanly inside the viewport */
div[data-testid="stTable"] {
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
}
div[data-testid="stTable"] table {
    width: max-content;
    min-width: 100%;
}
div[data-testid="stTable"] th {
    white-space: nowrap;
}
div[data-testid="stTable"] td {
    white-space: nowrap;
    vertical-align: top;
}
/* Give the last summary/diagnosis column a comfortable readable width so rows don't stretch vertically */
div[data-testid="stTable"] td:last-child {
    white-space: normal !important;
    min-width: 280px !important;
    max-width: 460px !important;
    line-height: 1.45 !important;
    text-align: left !important;
}
/* Keep Markdown report tables strictly inside their container with smooth horizontal scroll
   (scoped ONLY to containers holding a table so st.toggle / st.checkbox labels never become touch-scroll traps on mobile!) */
div[data-testid="stMarkdownContainer"]:has(table) {
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
}
div[data-testid="stMarkdownContainer"] table {
    display: block;
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    white-space: nowrap;
}
/* Ensure st.toggle / st.checkbox remain reliably tappable on iOS Safari & Android Chrome (both mobile & desktop-site modes) */
div[data-testid="stCheckbox"],
div[data-testid="stToggle"] {
    position: relative;
    z-index: 2;
}
div[data-testid="stCheckbox"] label,
div[data-testid="stToggle"] label,
label[data-baseweb="checkbox"] {
    touch-action: manipulation !important;
    cursor: pointer !important;
    min-height: 36px;
    align-items: center !important;
    -webkit-user-select: none;
    user-select: none;
}
label[data-baseweb="checkbox"] div[data-testid="stMarkdownContainer"] {
    overflow: visible !important;
    -webkit-overflow-scrolling: auto !important;
}
/* Stabilize st.dataframe (Glide Data Grid) horizontal touch-scrolling on mobile browsers */
div[data-testid="stDataFrame"] {
    max-width: 100%;
    overscroll-behavior-x: contain;
    touch-action: pan-x pan-y;
}
div[data-testid="stDataFrame"] canvas {
    touch-action: pan-x pan-y !important;
}
/* Prevent Streamlit Cloud top toolbar from clipping the main title on both desktop and mobile */
.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 3.5rem !important;
}
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
    h1 {
        font-size: 1.45rem !important;
        line-height: 1.3 !important;
    }
    h2, h3 {
        font-size: 1.15rem !important;
    }
    /* Hide desktop-only Plotly floating toolbar icons on phones so they never overlap chart titles */
    .modebar-container,
    .modebar {
        display: none !important;
    }
    /* Prevent long st.metric values (e.g. SIDEWAYS (盤整警戒)) from truncating on narrow phones */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {
        font-size: 1.55rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    /* Stack multi-column blocks cleanly on mobile */
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    /* Comfortable mobile touch targets */
    button[kind="primary"], button[kind="secondary"] {
        min-height: 44px !important;
    }
    div[data-testid="stMetric"] {
        padding: 0.55rem 0.7rem !important;
    }
    div[data-testid="stTable"] td:last-child {
        min-width: 240px !important;
        max-width: 320px !important;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Submartingale 雙市場量化與 AI 選股儀表板",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_mobile_rwd_css()

    st.title("📈 Submartingale 雙市場（台/美股）量化與 AI 選股儀表板")
    st.caption("結合計量統計單尾 t 檢定與 LLM 資訊集 (F_t) 基本面延續性評估")

    if "reports" not in st.session_state:
        st.session_state["reports"] = []
    if "quant_results" not in st.session_state:
        st.session_state["quant_results"] = []
    if "scanned_count" not in st.session_state:
        st.session_state["scanned_count"] = 0
    if "report_source" not in st.session_state:
        st.session_state["report_source"] = ""
    if "backtest_report" not in st.session_state:
        st.session_state["backtest_report"] = None
    if "backtest_meta" not in st.session_state:
        st.session_state["backtest_meta"] = {}
    if "regime_state" not in st.session_state:
        st.session_state["regime_state"] = None
    if "asset_mode" not in st.session_state:
        st.session_state["asset_mode"] = "STOCK"

    # Deep-link support from Telegram mobile notifications (?market=US&autoload=1)
    qp_market = str(st.query_params.get("market", "")).upper()
    qp_autoload = str(st.query_params.get("autoload", "")) == "1"
    default_market_label = {"TW": "台股 (TW)", "US": "美股 (US)", "ALL": "雙市場混合 (ALL)"}.get(
        qp_market, "台股 (TW)"
    )
    if qp_autoload and not st.session_state.get("_deep_link_autoloaded"):
        st.session_state["_deep_link_autoloaded"] = True
        target_mkt = qp_market if qp_market in ("TW", "US", "ALL") else "TW"
        path, loaded = load_latest_reports(market=target_mkt)
        q_path, loaded_q = load_latest_quant_results(market=target_mkt)
        if path is not None or q_path is not None:
            st.session_state["reports"] = loaded
            resolved_q = loaded_q if loaded_q else [r.quant for r in loaded]
            st.session_state["quant_results"] = resolved_q
            st.session_state["scanned_count"] = len(resolved_q) or len(loaded)
            src_name = Path(path).name if path is not None else Path(q_path).name  # type: ignore[arg-type]
            st.session_state["report_source"] = f"手機通知自動載入：{src_name}"

    # Direct deep-link routes:
    # - ?view=ticker&market=US&symbol=NVDA -> same-tab Ticker Deep Dive page
    # - ?view=ranking -> same-tab return directly to the Stock Ranking Leaderboard
    qp_view = str(st.query_params.get("view", "")).strip().lower()
    qp_mkt_direct = str(st.query_params.get("market", "")).strip().upper()
    qp_sym_direct = str(st.query_params.get("symbol", "")).strip().upper()
    if qp_view == "ticker" and qp_mkt_direct in ("US", "TW") and qp_sym_direct:
        qp_zh_direct = str(st.query_params.get("zh", "")).strip() == "1"
        render_ticker_deep_dive_page(qp_mkt_direct, qp_sym_direct, enable_zh_summary=qp_zh_direct)  # type: ignore[arg-type]
        st.divider()
        st.caption(
            "*免責聲明：本系統產出之統計檢定與估值報告僅供量化研究與資訊整理參考，"
            "不構成任何形式之投資買賣建議。*"
        )
        return
    if qp_view == "ranking":
        if st.button("🏠 返回完整 6 大分頁總覽", key="ranking_back_to_all_tabs_btn"):
            if "view" in st.query_params:
                del st.query_params["view"]
            st.rerun()
        render_stock_ranking_tab()
        st.divider()
        st.caption(
            "*免責聲明：本系統產出之統計檢定與估值報告僅供量化研究與資訊整理參考，"
            "不構成任何形式之投資買賣建議。*"
        )
        return

    # --- Main Tabbed View ---
    tab_live, tab_strict_wf, tab_portfolio, tab_dca, tab_backtest, tab_ranking = st.tabs(
        [
            "📈 即時選股掃描與詳細報表",
            "🛡️ 嚴格雙軌 Walk-Forward 驗證報表",
            "📊 歷史投資績效分析",
            "💰 定期定額 (DCA) 基準回測",
            "🧪 單點事件歷史回測 (Legacy)",
            "🏆 台美股標的排行與估值",
        ]
    )

    with tab_live:
        with st.container(border=True):
            st.markdown("##### ⚙️ 市場與掃描參數設定")
            r1_c1, r1_c2, r1_c3 = st.columns([1.15, 1.25, 1.0], vertical_alignment="top")
            with r1_c1:
                market_choice = st.segmented_control(
                    "目標市場",
                    options=["台股 (TW)", "美股 (US)", "雙市場混合 (ALL)"],
                    default=default_market_label,
                    key="live_market_choice",
                )
                market_label = market_choice or "台股 (TW)"
                market_code = {"台股 (TW)": "TW", "美股 (US)": "US", "雙市場混合 (ALL)": "ALL"}[market_label]
            with r1_c2:
                p_value_limit = st.slider(
                    "單尾 HAC t 檢定 p-value 上限",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.10,
                    step=0.005,
                    format="%.3f",
                    help="C2_v13 預設 0.10（90% 信心水準），兼顧趨勢統計顯著性與降低空手率。",
                    key="live_p_value_limit",
                )
                from services.rf_rate_provider import get_latest_rf_info
                _live_rf_us, _live_rf_us_src, _live_rf_us_dt = get_latest_rf_info("US", allow_network=False)
                _live_rf_tw, _live_rf_tw_src, _live_rf_tw_dt = get_latest_rf_info("TW", allow_network=False)
                st.caption(
                    f"📌 動態 $R_f$：美股 **{_live_rf_us:.2%}**（{_live_rf_us_dt}）｜"
                    f"台股 **{_live_rf_tw:.3%}**（{_live_rf_tw_dt}）｜"
                    f"回撤標準化 `<=1.25x` ｜ 目標波動 `13%`"
                )
            with r1_c3:
                enforce_liq = st.toggle("啟用流動性濾網 (近20日均成交額)", value=True, key="live_enforce_liq")
                enforce_fdr = st.toggle("啟用 BH-FDR 多重檢定校正", value=False, key="live_enforce_fdr")
                st.toggle(
                    "💵 閒置現金停泊短債",
                    value=True,
                    help="開啟時當主動持股 >= 2 檔或大盤進入 BEAR 空頭避險時，下方資金分配試算會自動建議將剩餘閒置現金可調度停泊於短債 ETF（美股 SGOV / 台股 00864B）；關閉則保留為現金。",
                    key="live_idle_cash_sweep_top",
                )

            r2_c1, r2_c2, r2_c3, r2_c4 = st.columns([1.15, 1.25, 0.72, 0.78], vertical_alignment="bottom")
            with r2_c1:
                asset_mode_choice = st.segmented_control(
                    "量化軌道模式",
                    options=["AUTO", "STOCK", "ETF"],
                    default="AUTO",
                    help="AUTO: 零 AI 自動依代號與名稱分流（ETF 採 3M/6M/12M、個股採 12-1M/6-1M）；或手動強制單一模式",
                    key="live_asset_mode_choice",
                )
                asset_mode = asset_mode_choice or "AUTO"
            with r2_c2:
                enable_ai_live = st.toggle(
                    "啟用 AI 基本面與新聞過審 (會呼叫 Tavily 與 Gemini API)",
                    value=False,
                    help="預設關閉（純量化模式：100% 依嚴格 7 大關下鞅濾網與波動定倉，不耗 AI/Tavily 額度）；勾選後才會對通過 7 關的 Top N 標的呼叫 AI 過審。",
                    key="live_enable_ai",
                )
                live_use_comp_top = st.toggle(
                    "📊 啟用綜合分數門檻",
                    value=True,
                    help="量化 50% + 基本面 P1/P3/P4 50%，完全無 AI 干涉、不消耗 Tavily 與 Gemini 額度！於掃描通過 7 大關之標的計算 Point-in-Time『綜合分數』並套用於下方資金分配試算。",
                    key="live_use_composite_gate_top",
                )
            with r2_c3:
                st.number_input(
                    "綜合分數門檻",
                    min_value=50.0,
                    max_value=90.0,
                    value=65.0,
                    step=5.0,
                    disabled=(not live_use_comp_top),
                    key="live_composite_th_top",
                )
            with r2_c4:
                live_max_single_weight_pct = st.number_input(
                    "單檔建議權重上限 (%)",
                    min_value=5,
                    max_value=100,
                    value=25,
                    step=5,
                    help="預設 25%（對齊 Tab 2、Tab 5 與 IBKR 模擬交易單檔風控上限）；多檔同日過關且加總超過大盤風險預算時仍會自動等比縮放",
                    key="live_max_single_weight_pct_v2",
                )

            top_n_for_ai = (
                st.slider(
                    "進入 AI 深度評估的 Top N 數量",
                    min_value=3,
                    max_value=20,
                    value=10,
                    step=1,
                    key="live_top_n_for_ai",
                )
                if enable_ai_live
                else 10
            )

            wl_c1, wl_c2 = st.columns([1.45, 1.0], vertical_alignment="bottom")
            with wl_c1:
                default_watchlist = _load_default_watchlist_str(market_code)
                watchlist_text = st.text_area(
                    "觀察名單 (Watchlist，逗號或換行分隔)",
                    value=default_watchlist,
                    height=115,
                    key=f"live_watchlist_{market_code}",
                )
                _wl_cnt = len(parse_watchlist_text(default_watchlist))
                _wl_label = (
                    "台股前 100 大"
                    if market_code == "TW"
                    else ("美股前 50 大" if market_code == "US" else "美股前 50 大＋台股前 100 大")
                )
                st.caption(f"📌 預設已自動載入每日觀察清單（{_wl_label}，共 `{_wl_cnt}` 檔｜來源：`configs/daily_watchlist.txt`）")
            with wl_c2:
                uploaded = st.file_uploader(
                    "或匯入自訂名單 (.txt / .csv)",
                    type=["txt", "csv"],
                    key="live_watchlist_upload",
                )
                if uploaded is not None:
                    watchlist_text = uploaded.read().decode("utf-8", errors="ignore")

                btn_c1, btn_c2 = st.columns(2)
                run_btn = btn_c1.button("🚀 立即執行線上掃描", width="stretch", type="primary", key="live_run_btn")
                load_btn = btn_c2.button("📂 載入最近一次歷史報告", width="stretch", key="live_load_btn")

        render_live_screening_guide(key_prefix="tab1_live_guide")

        # --- Action Handlers ---
        if run_btn:
            tickers = parse_watchlist_text(watchlist_text)
            if not tickers:
                st.warning("請輸入至少一檔股票代號再開始掃描。")
            else:
                progress_bar = st.progress(0.0, text="初始化掃描管線...")

                def _on_progress(pct: float, msg: str) -> None:
                    progress_bar.progress(pct, text=msg)

                all_reports: List[FinalStockReport] = []
                all_quant_results: List[QuantCheckResult] = []
                regime_states: list = []
                try:
                    if market_code == "ALL":
                        tw_tickers = [t for t in tickers if t.replace(".TW", "").replace(".TWO", "").isdigit()]
                        us_tickers = [t for t in tickers if t not in tw_tickers]
                        if tw_tickers:
                            all_reports.extend(
                                run_screening_pipeline(
                                    tickers=tw_tickers,
                                    market="TW",
                                    top_n_for_ai=top_n_for_ai,
                                    significance_level=p_value_limit,
                                    progress_callback=_on_progress,
                                    quant_results_out=all_quant_results,
                                    asset_mode=asset_mode,  # type: ignore[arg-type]
                                    enforce_liquidity_guard=enforce_liq,
                                    enforce_fdr=enforce_fdr,
                                    regime_state_out=regime_states,
                                    max_single_weight=float(live_max_single_weight_pct) / 100.0,
                                    enable_ai=enable_ai_live,
                                )
                            )
                        if us_tickers:
                            all_reports.extend(
                                run_screening_pipeline(
                                    tickers=us_tickers,
                                    market="US",
                                    top_n_for_ai=top_n_for_ai,
                                    significance_level=p_value_limit,
                                    progress_callback=_on_progress,
                                    quant_results_out=all_quant_results,
                                    asset_mode=asset_mode,  # type: ignore[arg-type]
                                    enforce_liquidity_guard=enforce_liq,
                                    enforce_fdr=enforce_fdr,
                                    regime_state_out=regime_states,
                                    max_single_weight=float(live_max_single_weight_pct) / 100.0,
                                    enable_ai=enable_ai_live,
                                )
                            )
                        all_reports.sort(key=lambda r: r.final_composite_score, reverse=True)
                        all_quant_results.sort(key=lambda q: q.quant_score, reverse=True)
                    else:
                        all_reports = run_screening_pipeline(
                            tickers=tickers,
                            market=market_code,  # type: ignore[arg-type]
                            top_n_for_ai=top_n_for_ai,
                            significance_level=p_value_limit,
                            progress_callback=_on_progress,
                            quant_results_out=all_quant_results,
                            asset_mode=asset_mode,  # type: ignore[arg-type]
                            enforce_liquidity_guard=enforce_liq,
                            enforce_fdr=enforce_fdr,
                            regime_state_out=regime_states,
                            max_single_weight=float(live_max_single_weight_pct) / 100.0,
                            enable_ai=enable_ai_live,
                        )

                    st.session_state["reports"] = all_reports
                    st.session_state["quant_results"] = all_quant_results
                    st.session_state["scanned_count"] = len(tickers)
                    mode_tag = "量化+AI" if enable_ai_live else "純量化"
                    st.session_state["report_source"] = f"線上即時掃描 ({market_code} / {asset_mode} / {mode_tag})"
                    st.session_state["regime_state"] = regime_states[0] if regime_states else None
                    st.session_state["asset_mode"] = asset_mode
                    st.success(
                        f"掃描完成（{mode_tag}）！共體檢 {len(all_quant_results)} 檔標的，{len(all_reports)} 檔通過 7 大關下鞅檢定。"
                    )
                except Exception as exc:
                    st.error(f"線上掃描發生錯誤：{exc}", title="掃描失敗")

        if load_btn:
            path, loaded = load_latest_reports(market=market_code)
            quant_path, loaded_quant = load_latest_quant_results(market=market_code)
            if path is None and quant_path is None:
                st.info(f"在 `data/reports/` 中尚未找到 `{market_code}` 的歷史報告檔案。")
            else:
                st.session_state["reports"] = loaded
                resolved_quant = loaded_quant if loaded_quant else [r.quant for r in loaded]
                st.session_state["quant_results"] = resolved_quant
                st.session_state["scanned_count"] = len(resolved_quant) or len(loaded)
                source_name = Path(path).name if path is not None else Path(quant_path).name  # type: ignore[arg-type]
                st.session_state["report_source"] = f"歷史報告：{source_name}"
                st.success(
                    f"已載入歷史報告：`{source_name}`（最終報告 {len(loaded)} 檔，量化體檢 {len(resolved_quant)} 檔）"
                )

        reports: List[FinalStockReport] = st.session_state["reports"]
        quant_results: List[QuantCheckResult] = st.session_state["quant_results"]

        # Sync 0-quota deterministic composite score (50% quant + 50% P1/P3/P4 fundamentals)
        # into Tab 1 leaderboard & KPI cards when composite gate is enabled in pure-quant mode,
        # so the top leaderboard matches the bottom idle-capital allocator 100%.
        display_reports: List[FinalStockReport] = list(reports)
        if live_use_comp_top and not enable_ai_live and display_reports:
            from services.fundamental_fetcher import (
                compute_deterministic_composite_score,
                fetch_point_in_time_fundamentals,
            )

            _today_iso = date.today().isoformat()
            _comp_th_val = float(st.session_state.get("live_composite_th_top", 65.0))
            _comp_cache: Dict[tuple, float] = st.session_state.setdefault("_live_comp_score_cache", {})
            _synced_reports: List[FinalStockReport] = []
            for _r in display_reports:
                _ckey = (_r.ticker, _r.market, round(float(_r.quant.quant_score), 4), _today_iso)
                if _ckey not in _comp_cache:
                    _b_obj = _find_cached_bundle_for_ticker(_r.ticker)
                    _pit_f = getattr(_b_obj, "fundamentals", None) if _b_obj is not None else None
                    if _pit_f is None:
                        try:
                            _pit_f = fetch_point_in_time_fundamentals(
                                ticker=_r.ticker,
                                market=_r.market,
                                eval_date=_today_iso,
                                prices_df=(_b_obj.prices if _b_obj is not None else None),
                            )
                        except Exception:
                            _pit_f = None
                    _c_res = compute_deterministic_composite_score(
                        quant_score=float(_r.quant.quant_score),
                        fundamentals=_pit_f,
                        threshold=_comp_th_val,
                    )
                    _comp_cache[_ckey] = round(float(_c_res.composite_score), 2)
                _synced_reports.append(
                    _r.model_copy(update={"final_composite_score": _comp_cache[_ckey]})
                )
            _synced_reports.sort(key=lambda _x: _x.final_composite_score, reverse=True)
            display_reports = _synced_reports

        _render_live_screening_tab(display_reports, quant_results)
        _raw_mode = st.session_state.get("asset_mode", "AUTO")
        _resolved_mode = (
            _raw_mode
            if _raw_mode in ("STOCK", "ETF")
            else ("ETF" if (quant_results and all(q.asset_mode == "ETF" for q in quant_results)) else "STOCK")
        )
        render_live_detailed_analysis_report(
            quant_results=quant_results,
            reports=display_reports,
            market=market_code,
            asset_mode=_resolved_mode,
            regime_state=st.session_state.get("regime_state"),
        )
        render_strategy_tranche_panel(
            quant_results=quant_results,
            reports=display_reports,
            market_code=market_code,
            asset_mode=_resolved_mode,
            regime_state=st.session_state.get("regime_state"),
        )

    with tab_strict_wf:
        render_strict_walk_forward_tab()

    with tab_portfolio:
        render_historical_portfolio_tab()

    with tab_dca:
        render_dca_benchmark_tab()

    with tab_backtest:
        _render_backtest_tab(default_market_code=market_code, p_value_limit=p_value_limit)

    with tab_ranking:
        render_stock_ranking_tab()

    # 4. Fixed Compliance Disclaimer Footer
    st.divider()
    st.caption(
        "*免責聲明：本系統產出之統計檢定與 AI 評估報告僅供量化研究與資訊整理參考，"
        "不構成任何形式之投資買賣建議。*"
    )


if __name__ == "__main__":
    main()
