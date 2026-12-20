"""Objective Markdown report formatters for live screening and dual-track analysis."""

from __future__ import annotations

from datetime import date
from typing import Optional, Sequence

from engines.regime_filter import MarketRegimeState
from models.schemas import (
    AssetModeType,
    FinalStockReport,
    HistoricalPortfolioReport,
    QuantCheckResult,
)


def generate_live_screening_markdown_report(
    quant_results: Sequence[QuantCheckResult],
    final_reports: Sequence[FinalStockReport],
    market: str,
    asset_mode: AssetModeType = "STOCK",
    regime_state: Optional[MarketRegimeState] = None,
    as_of: Optional[date] = None,
) -> str:
    """Build a complete, objective Markdown analysis report of all screened tickers."""
    report_day = (as_of or date.today()).isoformat()
    total = len(quant_results)
    passed = [q for q in quant_results if q.is_statistically_submartingale]
    rejected = [q for q in quant_results if not q.is_statistically_submartingale]

    lines = [
        f"# Submartingale / TSMOM 雙軌客觀量化分析報表 ({market} / {asset_mode})",
        f"- **產出日期**：{report_day}｜**總掃描標的數**：{total} 檔｜**通過嚴格量化檢定**：{len(passed)} 檔｜**未通過淘汰**：{len(rejected)} 檔",
        "",
    ]

    if regime_state is not None:
        lines.extend(
            [
                "## 1. 大盤體制診斷（Market Regime Filter）",
                f"- **對照基準**：`{regime_state.benchmark_ticker}`（截至 `{regime_state.as_of_date}`）",
                f"- **體制判定**：**{regime_state.regime}**｜**建議總風險預算**：`{regime_state.risk_multiplier:.0%}`",
                f"- **關鍵數據**：收盤相對 MA200 `{regime_state.close_vs_ma200_pct:+.2%}`｜12M 超額動能 `{regime_state.excess_mom_12m:+.2%}`｜20日年化波動率 `{regime_state.vol_20d_ann:.2%}`",
                f"- **判定說明**：{regime_state.explanation}",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. 全標的量化檢定數據明細（依量化綜合分數排序）",
            "",
            "| 代號 | 模式 | 判定 | 量化分 | 年化對數報酬 | EWMA波動 | HAC t (p) | FDR q | 多尺度 Z | 12-1M / 12M | 6-1M / 6M | 趨勢 R² | 下行波動比 | MDD | 建議權重 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for q in quant_results:
        status = "✅ 通過" if q.is_statistically_submartingale else "❌ 淘汰"
        ewma_v = q.ewma_volatility if q.ewma_volatility is not None else q.annualized_volatility
        hac_t = q.hac_t_statistic if q.hac_t_statistic is not None else q.t_statistic
        hac_p = q.hac_p_value if q.hac_p_value is not None else q.p_value
        fdr_s = f"{q.fdr_q_value:.4f}" if q.fdr_q_value is not None else "—"
        tsm_z = f"{q.tsm_z_score:+.2f}" if q.tsm_z_score is not None else "—"
        m12 = f"{q.mom_12_1m:+.1%}" if q.mom_12_1m is not None else "—"
        m6 = f"{q.mom_6_1m:+.1%}" if q.mom_6_1m is not None else "—"
        r2 = f"{q.trend_r_squared:+.2f}" if q.trend_r_squared is not None else "—"
        dvol = f"{q.downside_vol_spike_ratio:.2f}x" if q.downside_vol_spike_ratio is not None else "—"
        wt = f"{q.target_vol_weight:.1%}" if q.target_vol_weight is not None else "0.0%"
        lines.append(
            f"| `{q.ticker}` | {q.asset_mode} | {status} | {q.quant_score:.1f} | "
            f"{q.annualized_log_return:+.1%} | {ewma_v:.1%} | {hac_t:.2f} ({hac_p:.4f}) | "
            f"{fdr_s} | {tsm_z} | {m12} | {m6} | {r2} | {dvol} | {q.max_drawdown:.1%} | {wt} |"
        )

    lines.extend(["", "## 3. 逐檔客觀判定說明（通過與淘汰證據）", ""])
    for q in quant_results:
        lines.append(f"- **`{q.ticker}`**：{q.judgment_summary or ('通過量化檢定' if q.is_statistically_submartingale else '未通過：' + '；'.join(q.rejection_reasons))}")

    if final_reports:
        lines.extend(
            [
                "",
                "## 4. 實盤 AI 資訊集 (F_t) 基本面輔助審計摘要（僅供即時參考，不參與歷史回測）",
                "",
                "| 代號 | 名稱 | 綜合分數 | 量化分數 | AI 判定 | 延續信心 | AI 審計摘要 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for rep in final_reports:
            reason_clean = rep.ai_eval.reasoning_summary.replace("\n", " ").replace("|", "｜")
            lines.append(
                f"| `{rep.ticker}` | {rep.name} | {rep.final_composite_score:.1f} | "
                f"{rep.quant.quant_score:.1f} | **{rep.ai_eval.submartingale_verdict}** | "
                f"{rep.ai_eval.drift_continuation_score}/10 | {reason_clean} |"
            )

    lines.extend(["", "---", "*免責聲明：本報表由客觀計量檢定引擎產出，僅供研究分析，不構成投資建議。*"])
    return "\n".join(lines)


def generate_historical_portfolio_markdown_report(report: HistoricalPortfolioReport) -> str:
    """Build a complete Markdown historical portfolio attribution & accounting report."""
    xirr_str = f"{report.xirr_annualized:+.2%}" if report.xirr_annualized is not None else "N/A"
    timing_alpha_str = (
        f"{(report.xirr_annualized - report.twr_annualized):+.2%}"
        if report.xirr_annualized is not None
        else "N/A"
    )

    lines = [
        "# 實際歷史投資績效分析與歸因結算報告（Historical Portfolio Analytics & Attribution）",
        f"- **結算區間**：`{report.first_event_date}` ～ `{report.as_of_date}`（共 `{report.total_days}` 天 / `{report.total_years:.2f}` 年）",
        f"- **對照基準指數**：`{report.benchmark_ticker}`",
        "",
        "## 1. 核心雙軌績效與風險總覽",
        "",
        "| 指標 | 數值 | 說明 |",
        "| :--- | ---: | :--- |",
        f"| **目前總資產市值 (TWD)** | NT\\${report.current_total_value_twd:,.2f} | 持股未還原市價 + 帳面現金餘額 |",
        f"| **目前現金餘額 (TWD)** | NT\\${report.current_cash_twd:,.2f} | 帳面未投入現金 |",
        f"| **累積外部淨投入本金 (TWD)** | NT\\${report.cumulative_net_principal_twd:,.2f} | 累積入金 − 累積提領 |",
        f"| **總淨損益 (TWD)** | NT\\${report.net_total_pnl_twd:+,.2f} | 總累積報酬率 `{report.total_return_pct:+.2%}` |",
        f"| **歷史年化 TWR (時間加權)** | `{report.twr_annualized:+.2%}` | 基金淨值法（排除出入金干擾，衡量選股配置實力） |",
        f"| **歷史年化 XIRR (資金加權)** | `{xirr_str}` | 口袋真實複利報酬率（Timing Alpha: `{timing_alpha_str}`） |",
        f"| **同期基準年化報酬 ({report.benchmark_ticker})** | `{report.benchmark_twr_annualized:+.2%}` | 同期大盤參考基準 |",
        f"| **年化波動率 / 夏普比率** | `{report.portfolio_volatility_ann:.2%}` / `{report.portfolio_sharpe:.2f}` | 依每日單位淨值報酬計算 |",
        f"| **歷史最大回撤 (MDD)** | `{report.portfolio_max_drawdown:.2%}` | 發生區間：`{report.max_drawdown_period}` |",
        "",
        "## 2. 行為歸因診斷（TWR vs. XIRR）",
        f"> {report.attribution_diagnosis}",
        "",
        "## 3. 歷史損益結構拆解（移動平均成本法）",
        "",
        "| 損益項目 | 金額 (TWD) |",
        "| :--- | ---: |",
        f"| 已實現價差損益 (Realized PnL，已扣稅費) | NT\\${report.realized_pnl_twd:+,.2f} |",
        f"| 未實現帳面損益 (Unrealized PnL) | NT\\${report.unrealized_pnl_twd:+,.2f} |",
        f"| 累積實領現金股息淨額 (Dividends) | NT\\${report.total_dividends_twd:+,.2f} |",
        f"| 累積交易手續費與稅負摩擦 (Fees & Taxes) | NT\\${report.total_fees_and_taxes_twd:,.2f} |",
        "",
    ]

    if report.annual_breakdown:
        lines.extend(
            [
                "## 4. 逐年度績效對照表（Calendar Year Breakdown）",
                "",
                f"| 年度 | 年初淨值 | 年底淨值 | 組合年度 TWR | 基準年度報酬 ({report.benchmark_ticker}) | 年度超額報酬 | 當年度淨投入 (TWD) | 年底總資產 (TWD) |",
                "| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report.annual_breakdown:
            lines.append(
                f"| {row.year} | {row.start_nav:.4f} | {row.end_nav:.4f} | "
                f"{row.annual_twr_pct:+.2%} | {row.benchmark_annual_pct:+.2%} | "
                f"{row.excess_return_pct:+.2%} | NT\\${row.net_contribution_twd:+,.0f} | "
                f"NT\\${row.year_end_value_twd:,.0f} |"
            )
        lines.append("")

    if report.asset_summaries:
        lines.extend(
            [
                "## 5. 個股持倉與歷史損益明細",
                "",
                "| 代號 | 名稱 | 市場 | 幣別 | 現有股數 | 移動均價 | 最新收盤 | 目前市值 (TWD) | 權重 | 未實現損益 (TWD) | 未實現% | 已實現損益 (TWD) | 累積股息 (TWD) |",
                "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for a in report.asset_summaries:
            lines.append(
                f"| `{a.ticker}` | {a.name} | {a.market} | {a.currency} | "
                f"{a.current_shares:,.4f} | {a.avg_cost_local:,.2f} | {a.latest_price_local:,.2f} | "
                f"NT\\${a.market_value_twd:,.0f} | {a.weight_pct:.1%} | "
                f"NT\\${a.unrealized_pnl_twd:+,.0f} | {a.unrealized_pnl_pct:+.2%} | "
                f"NT\\${a.realized_pnl_twd:+,.0f} | NT\\${a.total_dividends_twd:+,.0f} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "*免責聲明：本報表係依據使用者登錄之真實歷史帳本與歷史未還原收盤價進行會計結算，僅供個人績效歸因研究，不構成投資建議。*",
        ]
    )
    return "\n".join(lines)
