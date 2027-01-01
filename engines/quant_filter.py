"""Layer 2: Refactored Dual-Track (ETF / STOCK) Submartingale & TSMOM Quantitative Engine.

Key upgrades over v1 (eliminating Phase 1 & Phase 2 audit defects):
1. Excess log returns (subtracting daily risk-free rate R_f / 252).
2. Ex-ante EWMA annualized volatility (Moskowitz, Ooi & Pedersen 2012 Eq. 1, 60d center of mass).
3. Newey-West (1987) HAC one-tailed t-test (robust to serial correlation & volatility clustering)
   plus batch Benjamini-Hochberg FDR q-values to control multiple-testing inflation.
4. Dual-track Multi-Scale Volatility-Standardized TSMOM:
   - ETF mode: 3M (63d), 6M (126d), 12M (252d) resonance.
   - STOCK mode: skips most recent 1 month (21d) to avoid short-term reversal (6-1M & 12-1M).
5. Asymmetric downside volatility spike ratio (penalizes crash volatility, not earnings gap-ups).
6. Orthogonalized quant_score (0-100) eliminating the 65% t-stat/Sharpe double-counting collinearity.
7. Objective human-readable `judgment_summary` for transparent dashboard reporting.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from models.exceptions import InvalidPriceDataError
from models.schemas import AssetModeType, QuantCheckResult, RegimeType, StockRawBundle
from services.data_cleaner import (
    DEFAULT_MIN_ADV_TW,
    DEFAULT_MIN_ADV_US,
    check_liquidity_guard,
    compute_adv_20d,
)
from services.rf_rate_provider import (
    DEFAULT_FALLBACK_RF_TW,
    DEFAULT_FALLBACK_RF_US,
    get_pit_risk_free_rate,
)


class QuantConfig(BaseModel):
    """Configurable parameters for dual-track Submartingale / TSMOM screening (C2_v13)."""

    asset_mode: AssetModeType = Field(default="STOCK", description="STOCK (12-1M/6-1M) 或 ETF (3M/6M/12M)")
    trading_days_per_year: int = Field(default=252, ge=1)
    use_dynamic_rf: bool = Field(
        default=True,
        description="是否啟用 Point-in-Time 動態無風險利率（美股 ^IRX 13週國庫券／台股央行重貼現率）",
    )
    risk_free_rate_tw: float = Field(default=DEFAULT_FALLBACK_RF_TW)
    risk_free_rate_us: float = Field(default=DEFAULT_FALLBACK_RF_US)
    significance_level: float = Field(default=0.10, gt=0.0, lt=1.0)
    ewma_center_of_mass: float = Field(default=60.0, gt=1.0)
    min_tsm_z: float = Field(default=0.0, description="多尺度標準化動能 Z 分數最低門檻")
    min_annualized_excess_return: float = Field(default=0.02, description="最低年化超額對數報酬門檻")
    max_vol_normalized_drawdown: Optional[float] = Field(
        default=1.25,
        gt=0.0,
        description="波動度標準化最大回撤上限 (|MDD| / EWMA波動率 <= 1.25)；設為 None 時退回固定 max_allowed_drawdown",
    )
    max_allowed_drawdown: float = Field(default=-0.35, lt=0.0, gt=-1.0)
    max_downside_vol_spike_ratio: float = Field(
        default=1.6,
        gt=0.0,
        description="近20日負報酬半標準差相對全樣本之最大容許倍數",
    )
    target_annual_vol: float = Field(default=0.13, gt=0.0)
    max_single_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    enforce_liquidity_guard: bool = Field(default=False, description="是否啟用近20日平均成交金額流動性濾網")
    min_adv_tw: float = Field(default=DEFAULT_MIN_ADV_TW, ge=0.0)
    min_adv_us: float = Field(default=DEFAULT_MIN_ADV_US, ge=0.0)
    enforce_fdr: bool = Field(default=False, description="批次掃描時是否要求 BH-FDR q-value < significance_level")


def compute_ewma_volatility(
    log_returns: np.ndarray,
    center_of_mass: float = 60.0,
    trading_days_per_year: int = 252,
) -> float:
    """Compute ex-ante annualized EWMA volatility (Moskowitz, Ooi & Pedersen 2012 Eq. 1).

    Parameter delta satisfies delta / (1 - delta) = center_of_mass (default 60 trading days).
    """
    n = len(log_returns)
    if n < 2:
        return 0.0
    delta = center_of_mass / (center_of_mass + 1.0)
    # Most recent observation has lag 0 (highest weight)
    lags = np.arange(n - 1, -1, -1, dtype=np.float64)
    weights = (1.0 - delta) * (delta ** lags)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        return 0.0
    weights /= w_sum

    r_bar = float(np.sum(weights * log_returns))
    ewma_var = float(np.sum(weights * ((log_returns - r_bar) ** 2)))
    if ewma_var <= 0.0 or not np.isfinite(ewma_var):
        return 0.0
    return float(np.sqrt(ewma_var * trading_days_per_year))


def compute_newey_west_hac_ttest(
    excess_returns: np.ndarray,
    max_lag: Optional[int] = None,
) -> Tuple[float, float]:
    """One-tailed Newey-West (1987) HAC t-test for H0: E[r_ex] <= 0 vs H1: E[r_ex] > 0.

    Corrects standard errors for serial autocorrelation and heteroskedasticity using the
    Bartlett kernel with automatic lag L = floor(4 * (N / 100)^(2/9)).
    """
    n = len(excess_returns)
    if n < 3:
        return 0.0, 1.0

    mean_r = float(np.mean(excess_returns))
    u = excess_returns - mean_r
    gamma_0 = float(np.dot(u, u) / n)
    if not np.isfinite(gamma_0) or gamma_0 <= 1e-24:
        return 0.0, 1.0

    lag = max_lag if max_lag is not None else int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    lag = max(1, min(lag, n - 2))

    long_run_var = gamma_0
    for k in range(1, lag + 1):
        bartlett_w = 1.0 - (k / (lag + 1.0))
        gamma_k = float(np.dot(u[k:], u[:-k]) / n)
        long_run_var += 2.0 * bartlett_w * gamma_k

    # Guard against rare negative finite-sample HAC variance estimates
    if not np.isfinite(long_run_var) or long_run_var <= 1e-24:
        long_run_var = gamma_0

    # Small-sample degrees-of-freedom adjustment N / (N - 1)
    se_hac = float(np.sqrt((long_run_var / n) * (n / (n - 1.0))))
    if se_hac <= 0.0 or not np.isfinite(se_hac):
        return 0.0, 1.0

    t_stat = float(mean_r / se_hac)
    p_val = float(stats.t.sf(t_stat, df=n - 1))
    if not np.isfinite(t_stat) or not np.isfinite(p_val):
        return 0.0, 1.0
    return t_stat, p_val


def compute_max_drawdown(closes: np.ndarray) -> float:
    """Compute maximum drawdown (<= 0.0) from peak to trough."""
    equity_curve = closes / closes[0]
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max
    return float(np.min(drawdowns))


def compute_positive_window_ratio(excess_returns: np.ndarray, window: int = 60) -> float:
    """Compute fraction of rolling 60-day windows with positive mean excess log return."""
    if len(excess_returns) < window:
        return 1.0 if float(np.mean(excess_returns)) > 0.0 else 0.0
    rolling_means = pd.Series(excess_returns).rolling(window=window).mean().dropna()
    if rolling_means.empty:
        return 0.0
    return float((rolling_means > 0.0).mean())


def compute_trend_r_squared(closes: np.ndarray) -> float:
    """Compute signed R^2 of linear regression of ln(price) on time index (-1.0 to +1.0)."""
    n = len(closes)
    if n < 5:
        return 0.0
    y = np.log(closes)
    x = np.arange(n, dtype=np.float64)
    x_dev = x - np.mean(x)
    y_dev = y - np.mean(y)
    ss_x = float(np.dot(x_dev, x_dev))
    ss_y = float(np.dot(y_dev, y_dev))
    if ss_x <= 0.0 or ss_y <= 1e-20:
        return 0.0
    cov_xy = float(np.dot(x_dev, y_dev))
    r = cov_xy / np.sqrt(ss_x * ss_y)
    r_sq = float(np.clip(r * r, 0.0, 1.0))
    return r_sq if cov_xy >= 0.0 else -r_sq


def compute_downside_vol_spike_ratio(
    log_returns: np.ndarray,
    short_window: int = 20,
) -> float:
    """Compute asymmetric downside semi-deviation spike ratio (recent 20d / full sample).

    Uses semi-deviation on negative returns only (`min(r, 0)^2`), so upside earnings
    gap-ups do NOT falsely trigger crash-volatility alarms.
    """
    neg_full = np.minimum(log_returns, 0.0)
    semi_full = float(np.sqrt(np.mean(neg_full ** 2)))
    if semi_full <= 1e-12 or not np.isfinite(semi_full):
        return 0.0

    recent = log_returns[-min(short_window, len(log_returns)) :]
    neg_recent = np.minimum(recent, 0.0)
    semi_recent = float(np.sqrt(np.mean(neg_recent ** 2)))
    return float(semi_recent / semi_full)


def compute_multi_scale_tsm(
    excess_returns: np.ndarray,
    ewma_vol: float,
    asset_mode: AssetModeType,
    trading_days_per_year: int = 252,
) -> Tuple[float, float, float]:
    """Compute multi-scale volatility-standardized TSMOM composite Z-score.

    Returns (tsm_z_score, mom_12m_or_12_1m, mom_6m_or_6_1m).
    - ETF mode: 3M (63d), 6M (126d), 12M (252d) without skip.
    - STOCK mode: skips most recent 21 trading days (short-term reversal avoidance),
      combining 6-1M and 12-1M standardized excess returns.
    """
    n = len(excess_returns)
    if n < 25 or ewma_vol <= 1e-12:
        return 0.0, 0.0, 0.0

    skip = 21 if (asset_mode == "STOCK" and n > 42) else 0
    end_idx = n - skip
    usable = excess_returns[:end_idx]
    m = len(usable)
    if m < 20:
        usable = excess_returns
        m = n

    def _window_ret_and_z(target_len: int) -> Tuple[float, float]:
        w = min(target_len, m)
        ret = float(np.sum(usable[-w:]))
        denom = ewma_vol * np.sqrt(w / float(trading_days_per_year))
        z = float(ret / denom) if denom > 1e-12 else 0.0
        return ret, z

    if asset_mode == "ETF":
        _, z_3m = _window_ret_and_z(63)
        mom_6m, z_6m = _window_ret_and_z(126)
        mom_12m, z_12m = _window_ret_and_z(252)
        z_comp = float((z_3m + z_6m + z_12m) / 3.0)
        return z_comp, mom_12m, mom_6m

    # STOCK mode: 6-1M (~105 trading days) and 12-1M (~231 trading days)
    mom_6_1m, z_6_1m = _window_ret_and_z(105)
    mom_12_1m, z_12_1m = _window_ret_and_z(231)
    z_comp = float((z_6_1m + z_12_1m) / 2.0)
    return z_comp, mom_12_1m, mom_6_1m


def apply_bh_fdr(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR adjusted q-values for a batch of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    q_values = [1.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        rank = rank_idx + 1
        val = min(running_min, float(p) * m / rank)
        running_min = max(0.0, min(1.0, val))
        q_values[orig_idx] = running_min
    return q_values


def _build_judgment_summary(
    ticker: str,
    asset_mode: AssetModeType,
    passed: bool,
    ann_log_ret: float,
    ewma_vol: float,
    hac_t: float,
    hac_p: float,
    tsm_z: float,
    trend_r2: float,
    downside_spike: float,
    max_dd: float,
    target_weight: float,
    rejection_reasons: Sequence[str],
    fdr_q: Optional[float] = None,
) -> str:
    """Build a transparent, objective Traditional Chinese diagnostic summary."""
    mode_label = "ETF 跨尺度動能" if asset_mode == "ETF" else "個股 12-1M/6-1M 下鞅"
    fdr_part = f"｜FDR q={fdr_q:.4f}" if fdr_q is not None else ""
    metrics_str = (
        f"[{mode_label}] 年化對數報酬 {ann_log_ret:+.1%}｜EWMA 波動 {ewma_vol:.1%}｜"
        f"HAC t={hac_t:.2f} (p={hac_p:.4f}{fdr_part})｜多尺度 Z={tsm_z:+.2f}｜"
        f"趨勢 R²={trend_r2:+.2f}｜下行波動比={downside_spike:.2f}x｜MDD={max_dd:.1%}"
    )
    if passed:
        return (
            f"✅ 通過嚴格量化檢定（建議波動率目標權重 {target_weight:.1%}）。"
            f"{metrics_str}。條件期望漂移具備統計顯著性且無明顯下行崩盤加速。"
        )
    reasons_joined = "；".join(rejection_reasons) if rejection_reasons else "未達綜合篩選標準"
    return f"❌ 未通過量化檢定（淘汰原因：{reasons_joined}）。{metrics_str}。"


def evaluate_submartingale(
    bundle: StockRawBundle,
    config: Optional[QuantConfig] = None,
    market_regime: Optional[RegimeType] = None,
) -> QuantCheckResult:
    """Run refactored deterministic dual-track Submartingale / TSMOM evaluation."""
    cfg = config or QuantConfig()

    sorted_prices = sorted(bundle.prices, key=lambda p: p.date)
    closes = np.asarray([p.close for p in sorted_prices], dtype=np.float64)

    if np.any(~np.isfinite(closes)) or np.any(closes <= 0.0):
        raise InvalidPriceDataError(
            f"Invalid non-positive or non-finite close price detected for {bundle.ticker}."
        )

    sample_days = int(len(closes))
    log_returns = np.log(closes[1:] / closes[:-1])
    max_drawdown = compute_max_drawdown(closes)
    adv_20d = compute_adv_20d(sorted_prices)

    r_bar = float(np.mean(log_returns))
    s = float(np.std(log_returns, ddof=1))

    # Zero-volatility / constant-price guard
    if not np.isfinite(s) or s == 0.0 or np.isclose(s, 0.0, atol=1e-15):
        annualized_log_return = float(r_bar * cfg.trading_days_per_year)
        reasons = ["負向或零漂移 (無顯著正向超額報酬)", "統計顯著性不足 (零波動或常數價格)"]
        return QuantCheckResult(
            ticker=bundle.ticker,
            market=bundle.market,
            asset_mode=cfg.asset_mode,
            sample_days=sample_days,
            annualized_log_return=annualized_log_return,
            annualized_volatility=0.0,
            ewma_volatility=0.0,
            t_statistic=0.0,
            p_value=1.0,
            hac_t_statistic=0.0,
            hac_p_value=1.0,
            sharpe_ratio=0.0,
            max_drawdown=max_drawdown,
            tsm_z_score=0.0,
            mom_12_1m=0.0,
            mom_6_1m=0.0,
            trend_r_squared=0.0,
            downside_vol_spike_ratio=0.0,
            adv_20d=adv_20d,
            target_vol_weight=0.0,
            market_regime=market_regime,
            is_statistically_submartingale=False,
            quant_score=0.0,
            rejection_reasons=reasons,
            judgment_summary=_build_judgment_summary(
                ticker=bundle.ticker,
                asset_mode=cfg.asset_mode,
                passed=False,
                ann_log_ret=annualized_log_return,
                ewma_vol=0.0,
                hac_t=0.0,
                hac_p=1.0,
                tsm_z=0.0,
                trend_r2=0.0,
                downside_spike=0.0,
                max_dd=max_drawdown,
                target_weight=0.0,
                rejection_reasons=reasons,
            ),
        )

    if cfg.use_dynamic_rf:
        as_of_date = sorted_prices[-1].date
        rf = get_pit_risk_free_rate(
            as_of_date=as_of_date,
            market=bundle.market,
            fallback_tw=cfg.risk_free_rate_tw,
            fallback_us=cfg.risk_free_rate_us,
        )
    else:
        rf = cfg.risk_free_rate_tw if bundle.market == "TW" else cfg.risk_free_rate_us
    rf_daily = rf / float(cfg.trading_days_per_year)
    excess_returns = log_returns - rf_daily

    annualized_log_return = float(r_bar * cfg.trading_days_per_year)
    annualized_excess_return = float(np.mean(excess_returns) * cfg.trading_days_per_year)
    annualized_volatility = float(s * np.sqrt(cfg.trading_days_per_year))
    ewma_vol = compute_ewma_volatility(
        log_returns,
        center_of_mass=cfg.ewma_center_of_mass,
        trading_days_per_year=cfg.trading_days_per_year,
    )
    eff_vol = ewma_vol if ewma_vol > 1e-12 else annualized_volatility
    sharpe_ratio = float(annualized_excess_return / annualized_volatility) if annualized_volatility > 0.0 else 0.0

    # Newey-West HAC one-tailed t-test on excess log returns
    hac_t, hac_p = compute_newey_west_hac_ttest(excess_returns)

    # Multi-scale volatility-standardized TSMOM
    tsm_z, mom_12, mom_6 = compute_multi_scale_tsm(
        excess_returns=excess_returns,
        ewma_vol=eff_vol,
        asset_mode=cfg.asset_mode,
        trading_days_per_year=cfg.trading_days_per_year,
    )

    # Trend smoothness & asymmetric downside risk
    trend_r2 = compute_trend_r_squared(closes)
    pos_window_ratio = compute_positive_window_ratio(excess_returns, window=60)
    downside_spike = compute_downside_vol_spike_ratio(log_returns, short_window=20)

    # Volatility-targeted position weight (MOP 2012 Eq. 5, long-only capped)
    raw_target_weight = float(min(cfg.max_single_weight, cfg.target_annual_vol / eff_vol))

    # Liquidity guard (optional in unit tests, enabled in production & strict backtest)
    is_liquid = True
    liquidity_reason: Optional[str] = None
    if cfg.enforce_liquidity_guard:
        is_liquid, adv_20d, liquidity_reason = check_liquidity_guard(
            sorted_prices,
            market=bundle.market,
            min_adv_tw=cfg.min_adv_tw,
            min_adv_us=cfg.min_adv_us,
        )

    # Hard screening criteria (strictly grounded in Phase 3 blueprint)
    rejection_reasons: List[str] = []
    if annualized_excess_return <= cfg.min_annualized_excess_return:
        if annualized_excess_return <= 0.0:
            rejection_reasons.append(f"負向超額漂移 (年化超額報酬 {annualized_excess_return:+.1%} <= 0%)")
        else:
            rejection_reasons.append(
                f"年化超額報酬不足 ({annualized_excess_return:+.1%} <= {cfg.min_annualized_excess_return:.1%})"
            )

    if hac_p >= cfg.significance_level:
        rejection_reasons.append(
            f"HAC 統計顯著性不足 (Newey-West t={hac_t:.2f}, p={hac_p:.4f} >= {cfg.significance_level:.2f})"
        )

    if tsm_z <= cfg.min_tsm_z:
        scale_lbl = "3M/6M/12M" if cfg.asset_mode == "ETF" else "6-1M & 12-1M"
        rejection_reasons.append(f"多尺度動能共振未達門檻 ({scale_lbl} 標準化 Z={tsm_z:+.2f} <= {cfg.min_tsm_z:.2f})")

    if mom_6 <= 0.0:
        mom_lbl = "6M" if cfg.asset_mode == "ETF" else "6-1M"
        rejection_reasons.append(f"中期動能背離 ({mom_lbl} 超額動能 {mom_6:+.1%} <= 0%，疑似見頂反轉)")

    if cfg.max_vol_normalized_drawdown is not None:
        norm_dd = (abs(max_drawdown) / eff_vol) if eff_vol > 1e-12 else 0.0
        if norm_dd > cfg.max_vol_normalized_drawdown:
            rejection_reasons.append(
                f"歷史下檔風險過高 (波動度標準化回撤 {norm_dd:.2f}x > {cfg.max_vol_normalized_drawdown:.2f}x，"
                f"MDD={max_drawdown:.1%} / EWMA波動={eff_vol:.1%})"
            )
    elif max_drawdown <= cfg.max_allowed_drawdown:
        rejection_reasons.append(
            f"歷史下檔風險過高 (最大回撤 {max_drawdown:.1%} <= {cfg.max_allowed_drawdown:.0%})"
        )

    if downside_spike > cfg.max_downside_vol_spike_ratio:
        rejection_reasons.append(
            f"非對稱下行波動突增 (近20日負報酬波動比 {downside_spike:.2f}x > {cfg.max_downside_vol_spike_ratio:.2f}x)"
        )

    if not is_liquid and liquidity_reason:
        rejection_reasons.append(liquidity_reason)

    is_statistically_submartingale = len(rejection_reasons) == 0

    # Orthogonalized quant_score (0-100):
    # 40% Risk-Adjusted Excess Drift | 30% Trend Smoothness | 30% Asymmetric Downside Defense
    s_drift = 0.5 * float(np.clip(tsm_z / 2.0, 0.0, 1.0)) + 0.5 * float(np.clip(hac_t / 3.0, 0.0, 1.0))
    s_smooth = 0.5 * float(np.clip(trend_r2, 0.0, 1.0)) + 0.5 * float(np.clip(pos_window_ratio, 0.0, 1.0))
    s_mdd = float(np.clip(1.0 + (max_drawdown / 0.40), 0.0, 1.0))
    s_dvol = float(np.clip(1.0 - max(0.0, downside_spike - 1.0) / 1.0, 0.0, 1.0))
    s_defense = 0.6 * s_mdd + 0.4 * s_dvol

    quant_score = round(100.0 * (0.40 * s_drift + 0.30 * s_smooth + 0.30 * s_defense), 2)
    final_target_weight = round(raw_target_weight, 4) if is_statistically_submartingale else 0.0

    summary = _build_judgment_summary(
        ticker=bundle.ticker,
        asset_mode=cfg.asset_mode,
        passed=is_statistically_submartingale,
        ann_log_ret=annualized_log_return,
        ewma_vol=eff_vol,
        hac_t=hac_t,
        hac_p=hac_p,
        tsm_z=tsm_z,
        trend_r2=trend_r2,
        downside_spike=downside_spike,
        max_dd=max_drawdown,
        target_weight=final_target_weight,
        rejection_reasons=rejection_reasons,
    )

    return QuantCheckResult(
        ticker=bundle.ticker,
        market=bundle.market,
        asset_mode=cfg.asset_mode,
        sample_days=sample_days,
        annualized_log_return=round(annualized_log_return, 6),
        annualized_volatility=round(annualized_volatility, 6),
        ewma_volatility=round(eff_vol, 6),
        t_statistic=round(hac_t, 4),
        p_value=round(hac_p, 6),
        hac_t_statistic=round(hac_t, 4),
        hac_p_value=round(hac_p, 6),
        sharpe_ratio=round(sharpe_ratio, 4),
        max_drawdown=round(max_drawdown, 6),
        tsm_z_score=round(tsm_z, 4),
        mom_12_1m=round(mom_12, 6),
        mom_6_1m=round(mom_6, 6),
        trend_r_squared=round(trend_r2, 4),
        downside_vol_spike_ratio=round(downside_spike, 4),
        adv_20d=round(adv_20d, 2),
        target_vol_weight=final_target_weight,
        market_regime=market_regime,
        is_statistically_submartingale=is_statistically_submartingale,
        quant_score=quant_score,
        rejection_reasons=rejection_reasons,
        judgment_summary=summary,
    )


def evaluate_batch(
    bundles: List[StockRawBundle],
    config: Optional[QuantConfig] = None,
    market_regime: Optional[RegimeType] = None,
) -> List[QuantCheckResult]:
    """Evaluate a batch of StockRawBundles, attach BH-FDR q-values, and sort descending by quant_score."""
    cfg = config or QuantConfig()
    results = [
        evaluate_submartingale(bundle, config=cfg, market_regime=market_regime)
        for bundle in bundles
    ]
    if not results:
        return []

    q_values = apply_bh_fdr([r.p_value for r in results])
    updated: List[QuantCheckResult] = []
    for res, q_val in zip(results, q_values):
        reasons = list(res.rejection_reasons)
        passed = res.is_statistically_submartingale
        if cfg.enforce_fdr and passed and q_val >= cfg.significance_level:
            passed = False
            reasons.append(f"多重檢定 FDR 校正未通過 (BH q={q_val:.4f} >= {cfg.significance_level:.2f})")

        target_w = res.target_vol_weight if passed else 0.0
        summary = _build_judgment_summary(
            ticker=res.ticker,
            asset_mode=res.asset_mode,
            passed=passed,
            ann_log_ret=res.annualized_log_return,
            ewma_vol=res.ewma_volatility or res.annualized_volatility,
            hac_t=res.hac_t_statistic if res.hac_t_statistic is not None else res.t_statistic,
            hac_p=res.hac_p_value if res.hac_p_value is not None else res.p_value,
            tsm_z=res.tsm_z_score or 0.0,
            trend_r2=res.trend_r_squared or 0.0,
            downside_spike=res.downside_vol_spike_ratio or 0.0,
            max_dd=res.max_drawdown,
            target_weight=target_w or 0.0,
            rejection_reasons=reasons,
            fdr_q=q_val,
        )
        updated.append(
            res.model_copy(
                update={
                    "fdr_q_value": round(q_val, 6),
                    "is_statistically_submartingale": passed,
                    "target_vol_weight": target_w,
                    "rejection_reasons": reasons,
                    "judgment_summary": summary,
                }
            )
        )

    updated.sort(key=lambda r: r.quant_score, reverse=True)
    return updated
