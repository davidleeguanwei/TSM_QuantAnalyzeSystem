"""Streamlit UI for SPEC 07: 台美股標的排行與查詢頁面 & 標的深度分析頁."""

from __future__ import annotations

import html
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings

from engines.valuation_backtest_engine import (
    FairValueBacktestReport,
    run_fair_value_5y_backtest,
)
from engines.valuation_engine import (
    ALL_GROWTH_PROFILES,
    RANKING_SNAPSHOT_PATH,
    StockRankingRow,
    TickerFundamentalsBundle,
    evaluate_ticker_ranking_row,
    fetch_ticker_fundamentals_bundle,
    get_profile_margin_band,
    load_full_ranking_universe,
    load_ranking_snapshot,
    sort_ranking_rows,
)
from models.schemas import MarketType
from services.metrics_guide_ui import render_stock_ranking_guide

# Representative multi-profile starter universe (US + TW, covering ETF / Growth / Compounder / Defensive / Cyclical)
DEFAULT_RANKING_UNIVERSE: List[Tuple[str, MarketType]] = [
    # US Core ETFs & High-Div / Bond ETFs
    ("SPY", "US"),
    ("QQQ", "US"),
    ("SCHD", "US"),
    ("TLT", "US"),
    ("SGOV", "US"),
    # US Compounders, Growth, Cyclicals & Defensives
    ("MSFT", "US"),
    ("AAPL", "US"),
    ("NVDA", "US"),
    ("COST", "US"),
    ("JNJ", "US"),
    ("MU", "US"),
    ("XOM", "US"),
    # TW Core ETFs, High-Div & Bond ETFs
    ("0050.TW", "TW"),
    ("0056.TW", "TW"),
    ("00878.TW", "TW"),
    ("00864B.TWO", "TW"),
    # TW Compounders, Growth, Cyclicals & Defensives
    ("2330.TW", "TW"),
    ("2317.TW", "TW"),
    ("2454.TW", "TW"),
    ("2412.TW", "TW"),
    ("2603.TW", "TW"),
    ("2002.TW", "TW"),
]

SORTABLE_COLUMN_OPTIONS: Dict[str, str] = {
    "預設順序": "",
    "成立時間 (年)": "inception_date",
    "歷年 CAGR": "cagr_all",
    "近一年報酬率": "return_1y",
    "歷年 MDD": "mdd_all",
    "近一年 MDD": "mdd_1y",
    "近一年波動率": "volatility_1y",
    "近一年夏普值": "sharpe_1y",
    "近一年索提諾比率": "sortino_1y",
    "歷年趨勢訊噪比 (t_obs)": "t_obs_all",
    "歷年趨勢 R²": "trend_r2_all",
    "近一年趨勢訊噪比 (t_obs)": "t_obs_1y",
    "近一年趨勢 R²": "trend_r2_1y",
}

PROFILE_BADGE_COLORS: Dict[str, str] = {
    "穩定複利型": "#059669",
    "高爆發成長型": "#7c3aed",
    "高波動成長型": "#db2777",
    "成熟價值／現金牛型": "#b45309",
    "題材脈衝型": "#d97706",
    "防禦牛皮型": "#0284c7",
    "區間盤整／無趨勢型": "#64748b",
    "景氣循環型": "#ea580c",
    "金融／利率敏感型": "#1d4ed8",
    "債券／固定收益型": "#475569",
    "槓桿／衍生性商品型": "#9333ea",
    "高股息型": "#0d9488",
    "價值陷阱／結構性衰退型": "#dc2626",
}


def _fmt_pct(val: Optional[float], signed: bool = True) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_fetch_and_evaluate(symbol: str, market: MarketType) -> Optional[Tuple[dict, dict]]:
    """Fetch real bundle + evaluate ranking row (returns JSON-serializable dicts for Streamlit cache)."""
    bundle = fetch_ticker_fundamentals_bundle(symbol, market, use_cache=True)
    if bundle is None:
        return None
    row = evaluate_ticker_ranking_row(bundle)
    return bundle.model_dump(), row.model_dump()


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_run_5y_backtest(symbol: str, market: MarketType, profile: str) -> Optional[dict]:
    bundle = fetch_ticker_fundamentals_bundle(symbol, market, use_cache=True)
    if bundle is None:
        return None
    # True daily dynamic fair value evaluation on every trading day (zero look-ahead)
    report = run_fair_value_5y_backtest(bundle, profile=profile, step_days=1)  # type: ignore[arg-type]
    return report.model_dump()


def _load_universe_rows(
    universe: Sequence[Tuple[str, MarketType]],
    progress_placeholder=None,
) -> List[StockRankingRow]:
    rows: List[StockRankingRow] = []
    total = len(universe)
    prog_bar = progress_placeholder.progress(0.0, text="正在載入真實歷史價格與財報數據...") if progress_placeholder else None
    for idx, (sym, mkt) in enumerate(universe, start=1):
        if prog_bar is not None:
            prog_bar.progress(idx / max(1, total), text=f"正在計算 ({idx}/{total})：{sym} ({mkt})...")
        res = _cached_fetch_and_evaluate(sym, mkt)
        if res is not None:
            _, row_dict = res
            rows.append(StockRankingRow.model_validate(row_dict))
    if prog_bar is not None:
        prog_bar.empty()
    return rows


_SUMMARY_ZH_CACHE_PATH: Path = settings.CACHE_DIR / "summary_zh_cache.json"


def _is_mostly_chinese(text: str) -> bool:
    if not text:
        return True
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    return cjk_count >= max(8, int(len(text) * 0.2))


def _resolve_gemini_api_key() -> Optional[str]:
    key = settings.GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY")
    if key:
        return str(key).strip()
    try:
        sec_key = st.secrets.get("GEMINI_API_KEY")
        if sec_key:
            return str(sec_key).strip()
    except Exception:
        pass
    return None


def _translate_business_summary_zh(symbol: str, summary_en: str) -> Tuple[Optional[str], Optional[str]]:
    """Translate an English company/ETF business summary to Traditional Chinese via Gemini (disk + session cached)."""
    cleaned = (summary_en or "").strip()
    if not cleaned or _is_mostly_chinese(cleaned):
        return None, None

    cache_key = f"{symbol.upper()}::{len(cleaned)}::{cleaned[:40]}"
    mem_cache: Dict[str, str] = st.session_state.setdefault("_summary_zh_mem_cache", {})
    if cache_key in mem_cache:
        return mem_cache[cache_key], None

    disk_cache: Dict[str, str] = {}
    if _SUMMARY_ZH_CACHE_PATH.exists():
        try:
            disk_cache = json.loads(_SUMMARY_ZH_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(disk_cache, dict) and cache_key in disk_cache:
                mem_cache[cache_key] = str(disk_cache[cache_key])
                return mem_cache[cache_key], None
        except Exception:
            disk_cache = {}

    api_key = _resolve_gemini_api_key()
    if not api_key:
        return None, "未設定 `GEMINI_API_KEY`，無法呼叫 Gemini 進行翻譯。"

    os.environ["GEMINI_API_KEY"] = api_key
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    try:
        import litellm

        prompt = (
            "請將以下美股公司／ETF 業務簡介精準翻譯成自然流暢的「繁體中文（台灣財經用語）」，"
            "保留專有名詞與產品名稱（可於括號保留英文），直接輸出翻譯結果，不要添加額外評論或前綴：\n\n"
            f"{cleaned}"
        )
        candidate_models = [
            "gemini/gemini-3.5-flash-lite",
            "gemini/gemini-3-flash-preview",
            settings.DEFAULT_LLM_MODEL,
        ]
        seen_m: set[str] = set()
        last_err = ""
        for model_name in candidate_models:
            if not model_name or model_name in seen_m:
                continue
            seen_m.add(model_name)
            try:
                resp = litellm.completion(
                    model=model_name,
                    api_key=api_key,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort="low",
                    drop_params=True,
                    max_tokens=1500,
                    timeout=30,
                )
                content = str(resp.choices[0].message.content or "").strip()
                if content:
                    mem_cache[cache_key] = content
                    disk_cache[cache_key] = content
                    try:
                        _SUMMARY_ZH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                        _SUMMARY_ZH_CACHE_PATH.write_text(
                            json.dumps(disk_cache, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    return content, None
            except Exception as exc:
                last_err = f"{model_name}: {exc}"
                continue
        return None, f"Gemini 翻譯暫時無法回應：{last_err[:160]}"
    except Exception as exc:
        return None, f"翻譯模組載入失敗：{exc}"


def _set_selected_ticker(market: MarketType, symbol: str, enable_zh: bool = False) -> None:
    st.session_state["ranking_selected_ticker"] = (market, symbol)
    st.session_state["ranking_enable_zh_summary"] = bool(enable_zh)
    try:
        st.query_params["view"] = "ticker"
        st.query_params["market"] = market
        st.query_params["symbol"] = symbol
        if enable_zh:
            st.query_params["zh"] = "1"
        elif "zh" in st.query_params:
            del st.query_params["zh"]
    except Exception:
        pass


def _clear_selected_ticker() -> None:
    st.session_state.pop("ranking_selected_ticker", None)
    try:
        st.query_params["view"] = "ranking"
        for k in ("market", "symbol"):
            if k in st.query_params:
                del st.query_params[k]
    except Exception:
        pass


def _render_fair_value_backtest_chart(
    bundle: TickerFundamentalsBundle,
    report: FairValueBacktestReport,
) -> go.Figure:
    """Dual-line interactive Plotly chart: 5Y Close vs Dynamic Fair Value step line + Hit/Miss markers."""
    bars_5y = bundle.bars[-min(len(bundle.bars), 5 * 252) :]
    px_dates = [b.date for b in bars_5y]
    px_closes = [b.close for b in bars_5y]

    pts = report.points
    fv_dates = [p.date for p in pts]
    fv_vals = [p.fair_value for p in pts]
    fv_low = [p.undervalued_price for p in pts]
    fv_high = [p.overvalued_price for p in pts]

    fig = go.Figure()

    band_pct_int = int(round(get_profile_margin_band(report.profile) * 100))
    # Fair value tiered safety-margin band (continuous daily dynamic curve)
    if fv_dates:
        fig.add_trace(
            go.Scatter(
                x=fv_dates,
                y=fv_high,
                mode="lines",
                line=dict(width=0, shape="linear"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fv_dates,
                y=fv_low,
                mode="lines",
                line=dict(width=0, shape="linear"),
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.10)",
                name=f"合理估值區間 (±{band_pct_int}%)",
                hoverinfo="skip",
            )
        )

    # Actual daily close price
    fig.add_trace(
        go.Scatter(
            x=px_dates,
            y=px_closes,
            mode="lines",
            name="真實收盤價",
            line=dict(color="#0f172a", width=2.0),
            hovertemplate="日期: %{x}<br>收盤價: %{y:.2f}<extra></extra>",
        )
    )

    # Dynamic fair value continuous daily line
    if fv_dates:
        fig.add_trace(
            go.Scatter(
                x=fv_dates,
                y=fv_vals,
                mode="lines",
                name="每日動態合理價",
                line=dict(color="#2563eb", width=2.2, shape="linear", dash="dash"),
                hovertemplate="評估日: %{x}<br>當日合理價: %{y:.2f}<extra></extra>",
            )
        )

    # Hit / Miss / Pending markers (subsample every 5th day on chart for visual clarity while full daily stats remain exact)
    pts_display = pts[::5] if len(pts) > 400 else pts
    for status, label, color, symbol in (
        ("HIT", "🟢 1年內觸及達標 (Hit)", "#059669", "circle"),
        ("MISS", "🔴 1年內未觸及 (Miss)", "#dc2626", "x"),
        ("PENDING", "⚪ 觀察期未滿1年 (不計入分母)", "#64748b", "diamond-open"),
    ):
        sub = [p for p in pts_display if p.status == status]
        if sub:
            fig.add_trace(
                go.Scatter(
                    x=[p.date for p in sub],
                    y=[p.close for p in sub],
                    mode="markers",
                    name=label,
                    marker=dict(color=color, size=6, symbol=symbol),
                    customdata=[
                        [
                            p.fair_value,
                            "低估" if p.signal == "UNDERVALUED" else ("高估" if p.signal == "OVERVALUED" else "合理"),
                            p.hit_date or "—",
                            f"{p.extreme_price_1y:.2f}" if p.extreme_price_1y is not None else "—",
                        ]
                        for p in sub
                    ],
                    hovertemplate=(
                        "評估日: %{x}<br>"
                        "當時收盤: %{y:.2f}<br>"
                        "當時合理價: %{customdata[0]:.2f} (%{customdata[1]})<br>"
                        "1年內極值: %{customdata[3]} | 觸及日: %{customdata[2]}"
                        "<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title=f"{bundle.symbol} 過去 5 年真實股價 vs 動態合理估值回測（零前視偏差）",
        height=500,
        margin=dict(l=20, r=20, t=48, b=135),
        hovermode="x unified",
        xaxis=dict(title="交易日期", tickangle=-35),
        yaxis=dict(title="股價"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig


def render_ticker_deep_dive_page(market: MarketType, symbol: str, enable_zh_summary: bool = False) -> None:
    """Public entry point for standalone deep-link route `?view=ticker&market=..&symbol=..`."""
    _render_ticker_deep_dive(market, symbol, enable_zh_summary=enable_zh_summary)


def _render_ticker_deep_dive(market: MarketType, symbol: str, enable_zh_summary: bool = False) -> None:
    """Render SPEC 3: 標的深度分析頁 (/ticker/[market]/[symbol])."""
    top_c1, top_c2 = st.columns([1.2, 4.0], vertical_alignment="center")
    with top_c1:
        if st.button("⬅️ 返回台美股排行榜", key="ranking_back_to_list_btn", width="stretch"):
            _clear_selected_ticker()
            st.rerun()
    with top_c2:
        st.caption(f"目前路由：`/ticker/{market}/{symbol}`（全動態即時運算，嚴格遵守 `filing_date <= t` 零前視偏差）")

    with st.spinner(f"正在載入 {symbol} ({market}) 完整歷史日線、Point-in-Time 財報與 5 年估值回測..."):
        res = _cached_fetch_and_evaluate(symbol, market)

    if res is None:
        st.error(f"無法取得 `{symbol}`（{market}）之真實市場資料，請確認代號是否正確或稍後再試。")
        return

    bundle_dict, row_dict = res
    bundle = TickerFundamentalsBundle.model_validate(bundle_dict)
    row = StockRankingRow.model_validate(row_dict)

    # --- 3.1 基礎資訊區塊 ---
    badge_color = PROFILE_BADGE_COLORS.get(row.growth_profile, "#334155")
    high_div_html = (
        ' <span style="background:#0ea5e9;color:#fff;padding:3px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;">💰 高股息特徵</span>'
        if (row.is_high_dividend and row.growth_profile != "高股息型")
        else ""
    )

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-bottom:8px;">
              <h2 style="margin:0;">{row.symbol} · {row.name}</h2>
              <span style="background:#1e293b;color:#fff;padding:3px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;">{row.market}</span>
              <span style="background:#e2e8f0;color:#0f172a;padding:3px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;">{row.sector}</span>
              <span style="background:{badge_color};color:#fff;padding:3px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;">🎯 {row.growth_profile_display}</span>
              {high_div_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f"**📋 成長定位判定依據**：{row.profile_reason}")
        if row.is_low_fit:
            dist_txt = f"（D = {row.min_centroid_distance:.2f} > 2.5）" if row.min_centroid_distance is not None else ""
            st.warning(
                f"⚠️ **非典型混合特徵（低擬合度{dist_txt}）**：該標的近期走勢結構特殊，與所有核心類型質心皆有顯著距離；下方動態合理估值僅供參考，請務必搭配基本面謹慎判讀。"
            )
        if row.is_short_history:
            st.info(
                "ℹ️ **歷史樣本未滿 3 年（< 750 交易日）**：該標的上市時間尚短、未歷經完整多空循環，系統已禁止其直接歸類為純「穩定複利型」，長期趨勢指標與合理價僅供參考。"
            )
        with st.expander("📖 業務簡介與追蹤說明 (Business Summary)", expanded=True):
            st.write(row.business_summary)
            if not _is_mostly_chinese(row.business_summary):
                zh_default = bool(enable_zh_summary or st.session_state.get("ranking_enable_zh_summary", False))
                zh_active = st.toggle(
                    "🌐 使用 Gemini 翻譯成繁體中文對照",
                    value=zh_default,
                    key=f"deepdive_zh_toggle_{row.symbol}",
                )
                if zh_active:
                    with st.spinner("正在呼叫 Gemini 翻譯業務簡介（首次翻譯後將自動快取）..."):
                        zh_text, zh_err = _translate_business_summary_zh(row.symbol, row.business_summary)
                    if zh_text:
                        st.divider()
                        st.markdown("**🇹🇼 繁體中文對照（Gemini 翻譯）**")
                        st.write(zh_text)
                    elif zh_err:
                        st.caption(f"⚠️ {zh_err}")

    # --- 3.3 動態合理股價與區間 ---
    st.markdown("### 💎 動態合理估值區間")
    if row.growth_profile == "槓桿／衍生性商品型" or row.asset_type == "LEVERAGED_ETF":
        st.warning(
            f"⚠️ **{row.valuation_model_name}**：{row.valuation_basis_note}  \n"
            "為避免誤導，系統已隱藏此類商品之基本面合理價與 5 年合理價回測曲線。"
        )
        render_stock_ranking_guide(key_prefix=f"tab6_deepdive_guide_{row.symbol}")
        with st.expander("📊 完整 15 項風險與趨勢指標體檢", expanded=True):
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("成立時間", row.inception_date or "—", delta=f"已成立 {row.inception_years:.1f} 年" if row.inception_years is not None else None, delta_color="off")
            m2.metric("歷年 CAGR", _fmt_pct(row.cagr_all))
            m3.metric("近一年報酬", _fmt_pct(row.return_1y))
            m4.metric("歷年 MDD", _fmt_pct(row.mdd_all))
            m5.metric("近一年 MDD", _fmt_pct(row.mdd_1y))
            m6, m7, m8, m9, m10 = st.columns(5)
            m6.metric("近一年波動率", _fmt_pct(row.volatility_1y, signed=False))
            m7.metric("近一年夏普值", _fmt_num(row.sharpe_1y))
            m8.metric("近一年索提諾", _fmt_num(row.sortino_1y))
            m9.metric("歷年 t_obs / R²", f"{_fmt_num(row.t_obs_all)} / {_fmt_num(row.trend_r2_all)}")
            m10.metric("近一年 t_obs / R²", f"{_fmt_num(row.t_obs_1y)} / {_fmt_num(row.trend_r2_1y)}")
        return
    band = row.margin_band_pct or get_profile_margin_band(row.growth_profile)
    band_pct_int = int(round(band * 100))
    prem_disc = row.premium_discount_pct
    if prem_disc is not None:
        prem_val_str = f"{prem_disc * 100:+.1f}%"
        if prem_disc <= -band:
            status_delta = "🟢 明顯低估"
        elif prem_disc < 0:
            status_delta = "🟢 折價區間"
        elif prem_disc <= band:
            status_delta = "🟡 合理偏高"
        else:
            status_delta = "🔴 明顯高估"
    else:
        prem_val_str = "—"
        status_delta = None

    k1, k2, k3, k4 = st.columns([0.85, 1.0, 1.35, 0.95])
    k1.metric("目前收盤價", _fmt_num(row.current_price))
    k2.metric("動態合理估值 (Fair Value)", _fmt_num(row.fair_value))
    k3.metric(
        f"合理區間 (±{band_pct_int}%)",
        f"{_fmt_num(row.undervalued_price)}~{_fmt_num(row.overvalued_price)}",
        delta=f"低估 {1.0 - band:.2f}x ~ 高估 {1.0 + band:.2f}x",
        delta_color="off",
    )
    k4.metric("目前溢折價狀態", prem_val_str, delta=status_delta, delta_color="off")

    st.info(
        f"**採用模型**：{row.valuation_model_name}  \n"
        f"**計算基準說明**：{row.valuation_basis_note}"
    )
    render_stock_ranking_guide(key_prefix=f"tab6_deepdive_guide_{row.symbol}")

    # Key Historical Stats Strip
    with st.expander("📊 完整 15 項風險與趨勢指標體檢", expanded=False):
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "成立時間",
            row.inception_date or "—",
            delta=f"已成立 {row.inception_years:.1f} 年" if row.inception_years is not None else None,
            delta_color="off",
        )
        m2.metric("歷年 CAGR", _fmt_pct(row.cagr_all))
        m3.metric("近一年報酬", _fmt_pct(row.return_1y))
        m4.metric("歷年 MDD", _fmt_pct(row.mdd_all))
        m5.metric("近一年 MDD", _fmt_pct(row.mdd_1y))

        m6, m7, m8, m9, m10 = st.columns(5)
        m6.metric("近一年波動率", _fmt_pct(row.volatility_1y, signed=False))
        m7.metric("近一年夏普值", _fmt_num(row.sharpe_1y))
        m8.metric("近一年索提諾", _fmt_num(row.sortino_1y))
        m9.metric("歷年 t_obs / R²", f"{_fmt_num(row.t_obs_all)} / {_fmt_num(row.trend_r2_all)}")
        m10.metric("近一年 t_obs / R²", f"{_fmt_num(row.t_obs_1y)} / {_fmt_num(row.trend_r2_1y)}")

    # --- 3.4 過去 5 年合理股價回測驗證 ---
    st.markdown("### 🔬 過去 5 年動態合理股價回測驗證（零前視偏差）")
    bt_dict = _cached_run_5y_backtest(bundle.symbol, bundle.market, row.growth_profile)
    if bt_dict is None:
        st.warning("歷史資料不足，無法執行 5 年估值回測。")
        return

    bt = FairValueBacktestReport.model_validate(bt_dict)
    hit_rate_str = f"{bt.hit_rate * 100:.1f}%" if bt.hit_rate is not None else "—"
    uv_pct = f"{bt.undervalued_hits / bt.undervalued_evaluated * 100:.1f}%" if bt.undervalued_evaluated > 0 else "—"
    uv_sub = f"{bt.undervalued_hits} / {bt.undervalued_evaluated} 次" if bt.undervalued_evaluated > 0 else None
    ov_pct = f"{bt.overvalued_hits / bt.overvalued_evaluated * 100:.1f}%" if bt.overvalued_evaluated > 0 else "—"
    ov_sub = f"{bt.overvalued_hits} / {bt.overvalued_evaluated} 次" if bt.overvalued_evaluated > 0 else None

    st.success(
        f"**過去 5 年估值一年內達標率：`{hit_rate_str}`**"
        f"（在 **{bt.evaluated_samples}** 次已走完 1 年觀察期的歷史評估中，有 **{bt.hit_samples}** 次於一年內觸及當時估算之合理價；"
        f"另有 {bt.pending_samples} 次近一年內樣本不納入分母）"
    )

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("總計 1 年內達標率", hit_rate_str, f"{bt.hit_samples} / {bt.evaluated_samples} 次", delta_color="off")
    b2.metric("低估訊號達標率", uv_pct, uv_sub, delta_color="off")
    b3.metric("高估訊號達標率", ov_pct, ov_sub, delta_color="off")
    b4.metric("總每日評估點數", f"{bt.total_samples} 日", f"含 {bt.pending_samples} 日觀察中", delta_color="off")

    fig = _render_fair_value_backtest_chart(bundle, bt)
    st.plotly_chart(fig, width="stretch", key=f"fv_bt_chart_{bundle.symbol}")

    with st.expander(f"📋 展開過去 5 年每日歷史估值明細（共 {len(bt.points)} 筆）", expanded=False):
        detail_rows = [
            {
                "評估日期": p.date,
                "當時收盤價": p.close,
                "當時合理價": p.fair_value,
                "訊號判定": "🟢 低估" if p.signal == "UNDERVALUED" else ("🔴 高估" if p.signal == "OVERVALUED" else "⚪ 合理"),
                "1年內結果": "✅ 達標 (Hit)" if p.status == "HIT" else ("❌ 未達標 (Miss)" if p.status == "MISS" else "⏳ 觀察中"),
                "1年內極值": p.extreme_price_1y,
                "首次觸及日": p.hit_date or "—",
                "當時採用模型": p.model_name,
            }
            for p in reversed(bt.points)
        ]
        st.dataframe(pd.DataFrame(detail_rows), width="stretch", height=380, hide_index=True)


def render_stock_ranking_tab() -> None:
    """Main entry point for Tab 6: 台美股標的排行與查詢頁面."""
    # Check URL query params for deep-link routing `/ticker/[market]/[symbol]`
    qp_view = str(st.query_params.get("view", "")).strip().lower()
    qp_mkt = str(st.query_params.get("market", "")).strip().upper()
    qp_sym = str(st.query_params.get("symbol", "")).strip().upper()
    if qp_view == "ticker" and qp_mkt in ("US", "TW") and qp_sym and "ranking_selected_ticker" not in st.session_state:
        st.session_state["ranking_selected_ticker"] = (qp_mkt, qp_sym)

    selected = st.session_state.get("ranking_selected_ticker")
    if selected is not None:
        sel_mkt, sel_sym = selected
        qp_zh = str(st.query_params.get("zh", "")).strip() == "1"
        _render_ticker_deep_dive(
            sel_mkt,
            sel_sym,
            enable_zh_summary=bool(qp_zh or st.session_state.get("ranking_enable_zh_summary", False)),
        )
        return

    st.subheader("🏆 台美股標的排行與動態估值查詢")
    st.caption(
        "所有指標（CAGR、MDD、波動率、夏普、索提諾、HAC 趨勢 t 值與方向性 R²）與合理估值均由真實歷史日線與 Point-in-Time 財報動態運算，絕無假資料。"
        "點擊任一標的列即可進入深度分析與 5 年合理股價回測頁。"
    )
    render_stock_ranking_guide(key_prefix="tab6_leaderboard_guide")

    # --- 2.1 頂部控制列 (左上方定位下拉 + 市場篩選；右上方即時模糊搜尋) ---
    with st.container(border=True):
        c_left1, c_left2, c_right = st.columns([1.3, 1.0, 1.5], vertical_alignment="bottom")
        with c_left1:
            selected_profile = st.selectbox(
                "🎯 成長定位篩選",
                options=list(ALL_GROWTH_PROFILES),
                index=0,
                key="ranking_profile_filter",
            )
        with c_left2:
            selected_market = st.segmented_control(
                "🌐 市場篩選",
                options=["全部", "US", "TW"],
                default="全部",
                key="ranking_market_filter",
            )
            if not selected_market:
                selected_market = "全部"
        with c_right:
            search_query = st.text_input(
                "🔍 即時模糊搜尋（代號或名稱，大小寫不敏感）",
                placeholder="輸入如 NVDA、SPY、2330、台積電、長榮...",
                key="ranking_search_input",
            ).strip()

        # Sorting controls (3-state: default / desc / asc)
        s1, s2, s3 = st.columns([1.6, 1.2, 1.0], vertical_alignment="bottom")
        with s1:
            sort_label = st.selectbox(
                "↕️ 排序欄位（Null / NaN 強制置底）",
                options=list(SORTABLE_COLUMN_OPTIONS.keys()),
                index=0,
                key="ranking_sort_col",
            )
        with s2:
            sort_dir_label = st.segmented_control(
                "排序方向",
                options=["預設", "降序 (DESC)", "升序 (ASC)"],
                default="預設",
                key="ranking_sort_dir",
            )
            if not sort_dir_label:
                sort_dir_label = "預設"
        with s3:
            if st.button(
                "🚀 直接深度分析",
                key="ranking_direct_go_btn",
                width="stretch",
                disabled=not bool(search_query),
                help="自動辨識台美股代號（數字為台股、英文為美股），直接進入深度分析頁",
            ):
                sym_clean = search_query.strip().upper()
                auto_mkt: MarketType = (
                    "TW"
                    if (sym_clean.endswith(".TW") or sym_clean.endswith(".TWO") or sym_clean[0].isdigit())
                    else "US"
                )
                _set_selected_ticker(
                    auto_mkt,
                    sym_clean,
                    enable_zh=bool(st.session_state.get("ranking_enable_zh_summary", False)),
                )
                st.rerun()

        enable_zh_summary = st.toggle(
            "🌐 進入標的頁面時自動呼叫 Gemini 翻譯英文業務簡介（中英對照，翻譯結果會快取省額度）",
            value=bool(st.session_state.get("ranking_enable_zh_summary", False)),
            key="ranking_enable_zh_summary",
        )

    # Load precomputed full ~210-ticker snapshot (<0.1s) and auto-reload if file mtime changed
    current_mtime = RANKING_SNAPSHOT_PATH.stat().st_mtime if RANKING_SNAPSHOT_PATH.exists() else None
    if (
        "ranking_rows_cache" not in st.session_state
        or st.session_state.get("ranking_snapshot_mtime") != current_mtime
    ):
        snap_rows, snap_gen_at = load_ranking_snapshot()
        if snap_rows:
            st.session_state["ranking_rows_cache"] = snap_rows
            st.session_state["ranking_snapshot_generated_at"] = snap_gen_at
            st.session_state["ranking_snapshot_mtime"] = current_mtime
        else:
            prog_holder = st.empty()
            st.session_state["ranking_rows_cache"] = _load_universe_rows(
                DEFAULT_RANKING_UNIVERSE,
                progress_placeholder=prog_holder,
            )
            st.session_state["ranking_snapshot_generated_at"] = "即時載入"
            st.session_state["ranking_snapshot_mtime"] = None

    all_rows: List[StockRankingRow] = st.session_state["ranking_rows_cache"]
    snap_ts = st.session_state.get("ranking_snapshot_generated_at", "")

    # Apply filters (Market -> Profile -> Search)
    filtered = all_rows
    if selected_market in ("US", "TW"):
        filtered = [r for r in filtered if r.market == selected_market]

    if selected_profile != "全部":
        filtered = [r for r in filtered if r.growth_profile == selected_profile]

    ad_hoc_loaded_symbol: Optional[str] = None
    if search_query:
        q_lower = search_query.lower()
        filtered = [
            r
            for r in filtered
            if (q_lower in r.symbol.lower()) or (q_lower in r.name.lower()) or (q_lower in r.sector.lower())
        ]
        # On-the-fly live lookup for arbitrary tickers outside the 210-ticker universe (ephemeral, NOT saved to snapshot)
        if not filtered and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-]{0,11}", search_query):
            sym_clean = search_query.strip().upper()
            if sym_clean.endswith(".TW") or sym_clean.endswith(".TWO") or sym_clean[0].isdigit():
                inferred_mkt: MarketType = "TW"
            elif selected_market in ("US", "TW"):
                inferred_mkt = selected_market  # type: ignore[assignment]
            else:
                inferred_mkt = "US"

            with st.spinner(f"「{sym_clean}」不在百大名單中，正在即時動態抓取歷史日線與財報計算..."):
                live_res = _cached_fetch_and_evaluate(sym_clean, inferred_mkt)
            if live_res is not None:
                _, live_row_dict = live_res
                live_row = StockRankingRow.model_validate(live_row_dict)
                filtered = [live_row]
                ad_hoc_loaded_symbol = live_row.symbol

    if ad_hoc_loaded_symbol:
        st.info(
            f"⚡ **`{ad_hoc_loaded_symbol}`** 不在預設 210 檔百大名單中，已為您即時動態運算（僅暫存於本次查詢快取，不會寫入固定排行榜資料庫）；"
            "直接點擊下方 **「代號/名稱」超連結** 即可進入完整估值、簡介與 5 年回測頁！"
        )

    # Apply strict 3-state sorting (Null/NaN always at bottom!)
    sort_field = SORTABLE_COLUMN_OPTIONS.get(sort_label, "")
    sort_dir: Literal["default", "asc", "desc"] = (
        "desc" if "DESC" in sort_dir_label else ("asc" if "ASC" in sort_dir_label else "default")
    )
    if sort_field and sort_dir == "default":
        sort_dir = "desc"
    sorted_rows = sort_ranking_rows(filtered, sort_field or None, direction=sort_dir)

    ts_badge = f"｜數據快照更新：{snap_ts} (UTC+8)" if snap_ts else ""
    st.caption(
        f"目前顯示 **{len(sorted_rows)}** / {len(all_rows)} 檔標的（含美股前 100 大＋台股前 100 大＋核心 ETF）{ts_badge}"
        "｜💡 **直接點擊「代號/名稱」超連結**即可開啟該標的深度分析與 5 年估值回測頁。"
    )

    if not sorted_rows:
        st.warning("目前篩選條件下無符合標的。若您想查詢清單外的任意台美股，請點擊右上方「🚀 深度分析搜尋代號」。")
        return

    # --- 2.2 排行榜資料表 (15 Columns, native same-tab <a target="_self"> hyperlinks, sticky header & first col) ---
    def _color_pct_html(val: Optional[float], signed: bool = True) -> str:
        if val is None or not math.isfinite(val):
            return '<span style="color:#94a3b8;">—</span>'
        txt = f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"
        if not signed:
            return txt
        color = "#059669" if val > 0 else ("#dc2626" if val < 0 else "#334155")
        return f'<span style="color:{color};font-weight:600;">{txt}</span>'

    def _num_html(val: Optional[float]) -> str:
        if val is None or not math.isfinite(val):
            return '<span style="color:#94a3b8;">—</span>'
        return f"{val:.2f}"

    rows_html_parts: List[str] = []
    for r in sorted_rows:
        sym_esc = html.escape(r.symbol)
        name_esc = html.escape(r.name)
        sec_esc = html.escape(r.sector)
        prof_esc = html.escape(r.growth_profile_display)
        inc_esc = html.escape(r.inception_display)
        zh_q = "&zh=1" if enable_zh_summary else ""
        href = f"?view=ticker&market={html.escape(r.market)}&symbol={sym_esc}{zh_q}"
        mkt_bg = "#1e293b" if r.market == "US" else "#0f766e"
        prof_bg = PROFILE_BADGE_COLORS.get(r.growth_profile, "#475569")

        rows_html_parts.append(
            "<tr>"
            f'<td class="rk-sticky-col"><a class="rk-link" href="{href}" target="_self">{sym_esc}｜{name_esc}</a></td>'
            f'<td class="rk-c"><span class="rk-mkt" style="background:{mkt_bg};">{html.escape(r.market)}</span></td>'
            f'<td>{sec_esc}</td>'
            f'<td><span class="rk-prof" style="background:{prof_bg};">{prof_esc}</span></td>'
            f'<td class="rk-nowrap">{inc_esc}</td>'
            f'<td class="rk-r">{_color_pct_html(r.cagr_all, signed=True)}</td>'
            f'<td class="rk-r">{_color_pct_html(r.return_1y, signed=True)}</td>'
            f'<td class="rk-r">{_color_pct_html(r.mdd_all, signed=True)}</td>'
            f'<td class="rk-r">{_color_pct_html(r.mdd_1y, signed=True)}</td>'
            f'<td class="rk-r">{_color_pct_html(r.volatility_1y, signed=False)}</td>'
            f'<td class="rk-r">{_num_html(r.sharpe_1y)}</td>'
            f'<td class="rk-r">{_num_html(r.sortino_1y)}</td>'
            f'<td class="rk-r">{_num_html(r.t_obs_all)}</td>'
            f'<td class="rk-r">{_num_html(r.trend_r2_all)}</td>'
            f'<td class="rk-r">{_num_html(r.t_obs_1y)}</td>'
            f'<td class="rk-r">{_num_html(r.trend_r2_1y)}</td>'
            "</tr>"
        )

    table_html = (
        "<style>"
        ".rk-wrap{max-height:540px;overflow:auto;border:1px solid #e2e8f0;border-radius:10px;background:#ffffff;}"
        ".rk-tbl{width:100%;border-collapse:separate;border-spacing:0;font-size:13.5px;color:#0f172a;}"
        ".rk-tbl thead th{position:sticky;top:0;z-index:3;background:#f8fafc;color:#334155;font-weight:700;"
        "padding:10px 12px;border-bottom:1px solid #cbd5e1;white-space:nowrap;text-align:left;}"
        ".rk-tbl thead th.rk-sticky-head{left:0;z-index:4;box-shadow:2px 0 4px rgba(15,23,42,0.06);}"
        ".rk-tbl thead th.rk-r{text-align:right;}"
        ".rk-tbl thead th.rk-c{text-align:center;}"
        ".rk-tbl tbody td{padding:9px 12px;border-bottom:1px solid #f1f5f9;white-space:nowrap;vertical-align:middle;}"
        ".rk-tbl tbody tr:hover td{background:#f8fafc;}"
        ".rk-tbl tbody td.rk-sticky-col{position:sticky;left:0;z-index:2;background:#ffffff;"
        "box-shadow:2px 0 4px rgba(15,23,42,0.05);max-width:260px;overflow:hidden;text-overflow:ellipsis;}"
        ".rk-tbl tbody tr:hover td.rk-sticky-col{background:#f8fafc;}"
        ".rk-tbl td.rk-r{text-align:right;font-variant-numeric:tabular-nums;}"
        ".rk-tbl td.rk-c{text-align:center;}"
        ".rk-link{color:#2563eb !important;text-decoration:none;font-weight:600;}"
        ".rk-link:hover{text-decoration:underline;color:#1d4ed8 !important;}"
        ".rk-mkt{color:#fff;padding:2px 7px;border-radius:6px;font-size:11.5px;font-weight:700;}"
        ".rk-prof{color:#fff;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;}"
        "</style>"
        '<div class="rk-wrap"><table class="rk-tbl">'
        "<thead><tr>"
        '<th class="rk-sticky-head">代號/名稱</th>'
        '<th class="rk-c">市場</th>'
        "<th>產業類別</th>"
        "<th>成長定位</th>"
        "<th>成立時間</th>"
        '<th class="rk-r">歷年 CAGR</th>'
        '<th class="rk-r">近一年報酬率</th>'
        '<th class="rk-r">歷年 MDD</th>'
        '<th class="rk-r">近一年 MDD</th>'
        '<th class="rk-r">近一年波動率</th>'
        '<th class="rk-r">近一年夏普值</th>'
        '<th class="rk-r">近一年索提諾比率</th>'
        '<th class="rk-r">歷年趨勢訊噪比</th>'
        '<th class="rk-r">歷年趨勢 R²</th>'
        '<th class="rk-r">近一年趨勢訊噪比</th>'
        '<th class="rk-r">近一年趨勢 R²</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows_html_parts)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    # Quick-jump dropdown fallback (great for mobile tap)
    q_c1, q_c2 = st.columns([3.0, 1.2], vertical_alignment="bottom")
    with q_c1:
        quick_options = [f"{r.symbol}｜{r.name} ({r.market} · {r.growth_profile_display})" for r in sorted_rows]
        picked_label = st.selectbox(
            "🔎 快速選擇標的進入深度分析頁",
            options=quick_options,
            index=0,
            key="ranking_quick_jump_select",
        )
    with q_c2:
        if st.button("📈 進入深度分析", key="ranking_quick_jump_btn", width="stretch", type="primary"):
            idx_pick = quick_options.index(picked_label)
            picked = sorted_rows[idx_pick]
            _set_selected_ticker(picked.market, picked.symbol, enable_zh=bool(enable_zh_summary))
            st.rerun()
