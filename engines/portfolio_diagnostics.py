"""Zero-Overfitting Portfolio Diagnostics: Diversification (Correlation / PCA / Sector) & Stress Testing.

Strictly read-only diagnostic utilities that NEVER alter core stock-selection rules,
scoring formulas, or Walk-Forward parameters:
1. Diversification Health Check:
   - Pairwise return correlation matrix & highest-correlated pair
   - PCA 1st-factor variance ratio & Effective Number of Independent Bets (Participation Ratio)
   - Sector concentration breakdown & HHI (zero-network-latency built-in US/TW sector map)
2. Block Bootstrap Worst-Case Drawdown Stress Test:
   - Circular moving block bootstrap (default block=21 trading days) preserving volatility clustering
   - Estimates 50% / 90% / 95% / 99% worst-case MDD and 5% / 50% / 95% CAGR fan
3. Parameter Plateau Neighborhood Sensitivity Check:
   - On-demand 3x3 neighborhood check around (holding_days, significance_level) to distinguish
     robust parameter plateaus from overfitted spikes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm as scipy_norm
from scipy.stats import skew as scipy_skew

from config import settings
from engines.strict_walk_forward_backtest import (
    WalkForwardConfig,
    WalkForwardReport,
    run_strict_walk_forward_backtest,
)
from models.schemas import MarketType, StockRawBundle

# ---------------------------------------------------------------------------
# Fast zero-latency sector mapping for US Top 100, TW Top 100 & Core ETFs
# ---------------------------------------------------------------------------

US_SECTOR_MAP: Dict[str, str] = {
    # Technology & Semiconductors
    "AAPL": "科技/硬體", "MSFT": "科技/軟體", "NVDA": "半導體/AI", "AVGO": "半導體/AI",
    "AMD": "半導體/AI", "INTC": "半導體/AI", "QCOM": "半導體/AI", "TXN": "半導體/AI",
    "MU": "半導體/AI", "LRCX": "半導體/AI", "KLAC": "半導體/AI", "ADI": "半導體/AI",
    "AMAT": "半導體/AI", "ASML": "半導體/AI", "TSM": "半導體/AI", "ORCL": "科技/軟體",
    "CRM": "科技/軟體", "ADBE": "科技/軟體", "NOW": "科技/軟體", "INTU": "科技/軟體",
    "PLTR": "科技/軟體", "PANW": "科技/軟體", "CRWD": "科技/軟體", "SHOP": "科技/軟體",
    "IBM": "科技/軟體", "ACN": "科技/軟體", "CSCO": "科技/硬體", "ANET": "科技/硬體",
    "DELL": "科技/硬體", "HPQ": "科技/硬體", "APP": "科技/軟體", "SNPS": "科技/軟體",
    "CDNS": "科技/軟體", "FTNT": "科技/軟體", "ARM": "半導體/AI", "MRVL": "半導體/AI",
    # Communication & Consumer Discretionary
    "GOOGL": "通訊/網路", "GOOG": "通訊/網路", "META": "通訊/網路", "NFLX": "通訊/網路",
    "DIS": "通訊/網路", "VZ": "通訊/網路", "T": "通訊/網路", "TMUS": "通訊/網路",
    "CMCSA": "通訊/網路", "CHTR": "通訊/網路",
    "AMZN": "非必需消費", "TSLA": "非必需消費", "HD": "非必需消費", "LOW": "非必需消費",
    "MCD": "非必需消費", "NKE": "非必需消費", "SBUX": "非必需消費", "BKNG": "非必需消費",
    "TJX": "非必需消費", "UBER": "非必需消費", "MELI": "非必需消費", "TGT": "非必需消費",
    "F": "非必需消費", "GM": "非必需消費", "ABNB": "非必需消費", "CMG": "非必需消費",
    # Consumer Staples
    "WMT": "必需消費", "COST": "必需消費", "PG": "必需消費", "KO": "必需消費",
    "PEP": "必需消費", "PM": "必需消費", "MDLZ": "必需消費", "MO": "必需消費",
    "CL": "必需消費", "KHC": "必需消費", "KR": "必需消費",
    # Financials
    "BRK-B": "金融", "JPM": "金融", "V": "金融", "MA": "金融", "BAC": "金融",
    "WFC": "金融", "GS": "金融", "MS": "金融", "AXP": "金融", "SPGI": "金融",
    "BLK": "金融", "C": "金融", "SCHW": "金融", "CB": "金融", "ICE": "金融",
    "CME": "金融", "BNY": "金融", "BK": "金融", "COF": "金融", "AIG": "金融",
    "MET": "金融", "USB": "金融", "PYPL": "金融", "PNC": "金融", "MMC": "金融",
    # Healthcare
    "LLY": "醫療保健", "UNH": "醫療保健", "JNJ": "醫療保健", "ABBV": "醫療保健",
    "TMO": "醫療保健", "MRK": "醫療保健", "ABT": "醫療保健", "ISRG": "醫療保健",
    "DHR": "醫療保健", "AMGN": "醫療保健", "PFE": "醫療保健", "SYK": "醫療保健",
    "GILD": "醫療保健", "BMY": "醫療保健", "CVS": "醫療保健", "ELV": "醫療保健",
    "CI": "醫療保健", "VRTX": "醫療保健", "REGN": "醫療保健", "BSX": "醫療保健",
    # Industrials, Energy Equipment & Aerospace
    "GE": "工業/國防", "CAT": "工業/國防", "RTX": "工業/國防", "HON": "工業/國防",
    "UNP": "工業/國防", "LMT": "工業/國防", "DE": "工業/國防", "BA": "工業/國防",
    "UPS": "工業/國防", "ADP": "工業/國防", "GWW": "工業/國防", "GD": "工業/國防",
    "NOC": "工業/國防", "EMR": "工業/國防", "FDX": "工業/國防", "MMM": "工業/國防",
    "ETN": "工業/能源設備", "GEV": "工業/能源設備", "VRT": "工業/能源設備",
    # Energy, Materials, Utilities, REITs
    "XOM": "能源", "CVX": "能源", "COP": "能源", "SLB": "能源", "EOG": "能源",
    "LIN": "原物料", "SHW": "原物料", "FCX": "原物料", "NEM": "原物料",
    "NEE": "公用事業", "SO": "公用事業", "DUK": "公用事業", "CEG": "公用事業",
    "VST": "公用事業", "EXC": "公用事業", "AEP": "公用事業",
    "PLD": "不動產", "AMT": "不動產", "EQIX": "不動產", "SPG": "不動產",
    # Core ETFs
    "SPY": "大盤指數 ETF", "VOO": "大盤指數 ETF", "VTI": "大盤指數 ETF",
    "QQQ": "科技指數 ETF", "SMH": "半導體 ETF", "SOXX": "半導體 ETF",
    "TLT": "長天期美債 ETF", "IEF": "中天期美債 ETF", "SHY": "短天期美債 ETF",
    "SGOV": "短天期美債 ETF", "BIL": "短天期美債 ETF",
    "GLD": "黃金商品 ETF", "IAU": "黃金商品 ETF", "DBC": "商品 ETF",
    "VNQ": "不動產 ETF", "EFA": "已開發國際 ETF", "EEM": "新興市場 ETF",
    "XLF": "金融 ETF", "XLE": "能源 ETF", "XLV": "醫療 ETF", "XLP": "必需消費 ETF",
}

TW_SECTOR_MAP: Dict[str, str] = {
    # 半導體
    "2330": "半導體", "2454": "半導體", "3711": "半導體", "2303": "半導體",
    "2379": "半導體", "3034": "半導體", "2344": "半導體", "2408": "半導體",
    "2337": "半導體", "3661": "半導體", "3443": "半導體", "6415": "半導體",
    "5269": "半導體", "2449": "半導體", "6239": "半導體",
    # AI 伺服器 / 電子代工 / 電腦週邊
    "2317": "電子/AI伺服器", "2382": "電子/AI伺服器", "2308": "電子/AI伺服器",
    "2357": "電子/AI伺服器", "3231": "電子/AI伺服器", "6669": "電子/AI伺服器",
    "3017": "電子/AI伺服器", "2301": "電子/AI伺服器", "2395": "電子/AI伺服器",
    "2376": "電子/AI伺服器", "2377": "電子/AI伺服器", "2356": "電子/AI伺服器",
    "2324": "電子/AI伺服器", "2353": "電子/AI伺服器", "4938": "電子/AI伺服器",
    "2385": "電子/AI伺服器",
    # 網通 / 光電 / PCB / 零組件
    "2345": "網通/零組件", "2327": "網通/零組件", "3008": "網通/零組件",
    "2409": "網通/零組件", "3481": "網通/零組件", "3037": "網通/零組件",
    "8046": "網通/零組件", "3189": "網通/零組件", "2368": "網通/零組件",
    "2383": "網通/零組件", "3653": "網通/零組件", "3533": "網通/零組件",
    "2059": "網通/零組件", "2313": "網通/零組件", "2474": "網通/零組件",
    "6176": "網通/零組件", "6285": "網通/零組件", "2360": "網通/零組件",
    "2347": "電子通路", "3036": "電子通路", "3702": "電子通路",
    # 金融保險
    "2881": "金融", "2882": "金融", "2891": "金融", "2886": "金融",
    "2884": "金融", "2885": "金融", "2892": "金融", "5880": "金融",
    "2880": "金融", "2883": "金融", "2890": "金融", "2887": "金融",
    "5871": "金融", "5876": "金融",
    # 電信
    "2412": "電信", "3045": "電信", "4904": "電信",
    # 航運
    "2603": "航運", "2609": "航運", "2615": "航運", "2618": "航運", "2610": "航運",
    # 重電 / 機電
    "1519": "重電/機電", "1513": "重電/機電", "1504": "重電/機電",
    "1590": "重電/機電", "2049": "重電/機電", "1605": "重電/機電", "2371": "重電/機電",
    # 傳產 / 塑化 / 鋼鐵 / 食品 / 消費 / 生技
    "2002": "傳產/原物料", "1301": "傳產/原物料", "1303": "傳產/原物料",
    "1326": "傳產/原物料", "6505": "傳產/原物料", "1101": "傳產/原物料",
    "1402": "傳產/原物料", "2105": "傳產/原物料",
    "1216": "消費/內需", "2207": "消費/內需", "2912": "消費/內需",
    "9910": "消費/內需", "9904": "消費/內需", "1476": "消費/內需",
    "1477": "消費/內需", "8454": "消費/內需", "9921": "消費/內需",
    "6446": "生技醫療", "6409": "電子/AI伺服器",
    # 台股核心 ETF
    "0050": "大盤指數 ETF", "006208": "大盤指數 ETF", "0056": "高股息 ETF",
    "00878": "高股息 ETF", "00919": "高股息 ETF", "00713": "低波高息 ETF",
    "00679B": "美債 ETF", "00687B": "美債 ETF", "00865B": "短債 ETF",
    "00635U": "黃金 ETF", "00646": "美股指數 ETF", "00662": "美股科技 ETF",
}


_GICS_EN_TO_ZH: Dict[str, str] = {
    "Technology": "科技",
    "Financial Services": "金融",
    "Financials": "金融",
    "Healthcare": "醫療保健",
    "Health Care": "醫療保健",
    "Consumer Defensive": "必需消費",
    "Consumer Staples": "必需消費",
    "Consumer Cyclical": "非必需消費",
    "Consumer Discretionary": "非必需消費",
    "Industrials": "工業/製造",
    "Energy": "能源",
    "Utilities": "公用事業",
    "Communication Services": "通訊/網路",
    "Basic Materials": "原物料",
    "Materials": "原物料",
    "Real Estate": "不動產",
}

_SECTOR_CACHE_PATH: Path = settings.CACHE_DIR / "sector_cache.json"
_SECTOR_MEM_CACHE: Optional[Dict[str, str]] = None


def _load_sector_cache() -> Dict[str, str]:
    global _SECTOR_MEM_CACHE
    if _SECTOR_MEM_CACHE is not None:
        return _SECTOR_MEM_CACHE
    try:
        if _SECTOR_CACHE_PATH.exists():
            data = json.loads(_SECTOR_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _SECTOR_MEM_CACHE = {str(k): str(v) for k, v in data.items()}
                return _SECTOR_MEM_CACHE
    except Exception:
        pass
    _SECTOR_MEM_CACHE = {}
    return _SECTOR_MEM_CACHE


def _save_sector_cache(cache: Dict[str, str]) -> None:
    try:
        _SECTOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SECTOR_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def resolve_ticker_sector(ticker: str, market: MarketType, allow_network: bool = False) -> str:
    """Resolve a ticker's sector via built-in maps -> local disk cache -> optional yfinance GICS lookup."""
    clean = ticker.upper().replace(".TW", "").replace(".TWO", "").strip()
    if market == "TW":
        if clean in TW_SECTOR_MAP:
            return TW_SECTOR_MAP[clean]
        if clean.startswith("00"):
            return "台股 ETF"
    else:
        if clean in US_SECTOR_MAP:
            return US_SECTOR_MAP[clean]

    cache_key = f"{market}:{clean}"
    cache = _load_sector_cache()
    if cache_key in cache and cache[cache_key]:
        return cache[cache_key]

    if allow_network:
        try:
            import yfinance as yf

            yf_sym = ticker if (market == "US" or "." in ticker) else f"{clean}.TW"
            info = yf.Ticker(yf_sym).info or {}
            quote_type = str(info.get("quoteType", "")).upper()
            raw_sec = str(info.get("sector", "")).strip()
            resolved = ""
            if raw_sec:
                resolved = _GICS_EN_TO_ZH.get(raw_sec, raw_sec)
            elif quote_type == "ETF":
                resolved = "台股 ETF" if market == "TW" else "美股 ETF"
            if resolved:
                cache[cache_key] = resolved
                _save_sector_cache(cache)
                return resolved
        except Exception:
            pass

    return "其他/未分類"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class SectorExposureRow(BaseModel):
    sector: str
    count: int
    weight_share: float
    tickers: str


class DiversificationDiagnostics(BaseModel):
    """Read-only correlation, PCA & sector concentration diagnostics."""

    universe_size: int
    aligned_days: int
    tickers: List[str] = Field(default_factory=list)
    avg_pairwise_corr: float = 0.0
    max_pairwise_corr: float = 0.0
    max_corr_pair: str = ""
    min_pairwise_corr: float = 0.0
    min_corr_pair: str = ""
    pc1_variance_ratio: float = 0.0
    effective_n_bets: float = 0.0
    diversification_ratio_pct: float = 0.0
    top_sector: str = ""
    top_sector_share: float = 0.0
    sector_hhi: float = 0.0
    sector_breakdown: List[SectorExposureRow] = Field(default_factory=list)
    corr_matrix: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    health_level: str = "HEALTHY"  # HEALTHY | MODERATE | CONCENTRATED
    summary_notes: List[str] = Field(default_factory=list)


class BootstrapStressReport(BaseModel):
    """Circular moving-block bootstrap stress test results."""

    trading_days: int
    block_size: int
    n_simulations: int
    observed_cagr: float
    observed_mdd: float
    observed_sharpe: float
    boot_mdd_p50: float
    boot_mdd_p75: float
    boot_mdd_p90: float
    boot_mdd_p95: float
    boot_mdd_p99: float
    mdd_p95_multiplier: float
    boot_cagr_p05: float
    boot_cagr_p50: float
    boot_cagr_p95: float
    prob_positive_cagr: float
    simulated_mdds: List[float] = Field(default_factory=list)
    simulated_cagrs: List[float] = Field(default_factory=list)
    stress_verdict: str = ""


class PlateauCell(BaseModel):
    holding_days: int
    significance_level: float
    is_base: bool
    full_cagr: float
    oos_cagr: float
    sharpe: float
    mdd: float
    calmar: float
    trade_count: int


class ParameterPlateauReport(BaseModel):
    """3x3 neighborhood parameter sensitivity (plateau vs. spike) report."""

    base_holding_days: int
    base_alpha: float
    holding_grid: List[int] = Field(default_factory=list)
    alpha_grid: List[float] = Field(default_factory=list)
    cells: List[PlateauCell] = Field(default_factory=list)
    positive_oos_ratio: float = 0.0
    median_sharpe: float = 0.0
    base_sharpe: float = 0.0
    sharpe_std: float = 0.0
    plateau_verdict: str = ""


# ---------------------------------------------------------------------------
# 1. Diversification, Correlation Matrix, PCA & Sector Exposure
# ---------------------------------------------------------------------------

def compute_diversification_diagnostics(
    asset_bundles: Dict[str, StockRawBundle],
    market: MarketType,
    lookback_days: int = 252,
    ticker_weights: Optional[Dict[str, float]] = None,
    allow_sector_network: bool = False,
) -> DiversificationDiagnostics:
    """Compute pairwise return correlation, PCA effective bets, and sector concentration."""
    if not asset_bundles:
        return DiversificationDiagnostics(
            universe_size=0,
            aligned_days=0,
            health_level="MODERATE",
            summary_notes=["標的池為空，無法計算相關性與分散度。"],
        )

    # Build aligned daily log-return DataFrame
    ret_series: Dict[str, pd.Series] = {}
    for raw_t, bundle in asset_bundles.items():
        if not bundle.prices or len(bundle.prices) < 30:
            continue
        dates = [p.date for p in bundle.prices]
        closes = np.asarray([float(p.close) for p in bundle.prices], dtype=np.float64)
        valid = closes > 0
        if np.sum(valid) < 30:
            continue
        s = pd.Series(closes[valid], index=pd.Index(np.asarray(dates)[valid]))
        s = s[~s.index.duplicated(keep="last")].sort_index()
        ratio = (s / s.shift(1)).dropna()
        log_ret = pd.Series(np.log(ratio.to_numpy(dtype=np.float64)), index=ratio.index)
        if len(log_ret) >= 20:
            ret_series[bundle.ticker] = log_ret

    tickers = sorted(ret_series.keys())
    n_assets = len(tickers)

    # Sector breakdown (works even for 1 asset)
    raw_weights: Dict[str, float] = {}
    if ticker_weights:
        total_w = sum(max(0.0, float(ticker_weights.get(t, 0.0))) for t in tickers)
        if total_w > 0:
            for t in tickers:
                raw_weights[t] = max(0.0, float(ticker_weights.get(t, 0.0))) / total_w
    if not raw_weights and n_assets > 0:
        for t in tickers:
            raw_weights[t] = 1.0 / n_assets

    sec_buckets: Dict[str, List[str]] = {}
    sec_weights: Dict[str, float] = {}
    for t in tickers:
        sec = resolve_ticker_sector(t, market, allow_network=allow_sector_network)
        sec_buckets.setdefault(sec, []).append(t)
        sec_weights[sec] = sec_weights.get(sec, 0.0) + raw_weights.get(t, 0.0)

    sector_rows = [
        SectorExposureRow(
            sector=sec,
            count=len(tlist),
            weight_share=round(sec_weights[sec], 4),
            tickers=", ".join(tlist),
        )
        for sec, tlist in sorted(sec_buckets.items(), key=lambda kv: (-sec_weights[kv[0]], kv[0]))
    ]
    top_sector = sector_rows[0].sector if sector_rows else ""
    top_sector_share = sector_rows[0].weight_share if sector_rows else 0.0
    sector_hhi = float(sum(r.weight_share ** 2 for r in sector_rows))

    if n_assets < 2:
        return DiversificationDiagnostics(
            universe_size=n_assets,
            aligned_days=len(next(iter(ret_series.values()))) if ret_series else 0,
            tickers=tickers,
            pc1_variance_ratio=1.0 if n_assets == 1 else 0.0,
            effective_n_bets=float(n_assets),
            diversification_ratio_pct=100.0 if n_assets == 1 else 0.0,
            top_sector=top_sector,
            top_sector_share=top_sector_share,
            sector_hhi=round(sector_hhi, 4),
            sector_breakdown=sector_rows,
            health_level="CONCENTRATED",
            summary_notes=["標的池僅有 1 檔標的，無法形成橫截面分散效果。"],
        )

    df_ret = pd.DataFrame({t: ret_series[t] for t in tickers}).dropna(how="any")
    if len(df_ret) > lookback_days:
        df_ret = df_ret.iloc[-lookback_days:]

    aligned_days = len(df_ret)
    if aligned_days < 20:
        # Fallback to pairwise complete observations if strict intersection is short
        df_ret = pd.DataFrame({t: ret_series[t] for t in tickers}).iloc[-lookback_days:]
        aligned_days = int(df_ret.notna().sum().min())

    corr_df = df_ret.corr().fillna(0.0)
    corr_np = corr_df.to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(corr_np, 1.0)
    corr_np = np.clip(corr_np, -1.0, 1.0)

    # Off-diagonal pairwise stats
    iu = np.triu_indices(n_assets, k=1)
    off_vals = corr_np[iu]
    avg_corr = float(np.mean(off_vals)) if len(off_vals) > 0 else 0.0
    max_idx = int(np.argmax(off_vals))
    min_idx = int(np.argmin(off_vals))
    max_corr = float(off_vals[max_idx])
    min_corr = float(off_vals[min_idx])
    max_pair = f"{tickers[iu[0][max_idx]]} ↔ {tickers[iu[1][max_idx]]}"
    min_pair = f"{tickers[iu[0][min_idx]]} ↔ {tickers[iu[1][min_idx]]}"

    # PCA on correlation matrix (symmetric PSD)
    eigvals = np.linalg.eigvalsh(corr_np)
    eigvals = np.maximum(eigvals, 0.0)
    eig_sum = float(np.sum(eigvals))
    if eig_sum > 0:
        pc1_ratio = float(np.max(eigvals) / eig_sum)
        eff_n_bets = float((eig_sum ** 2) / np.sum(eigvals ** 2))
    else:
        pc1_ratio = 1.0
        eff_n_bets = 1.0
    div_ratio_pct = (eff_n_bets / float(n_assets)) * 100.0

    # Plain-language health assessment
    notes: List[str] = []
    risk_flags = 0
    if avg_corr >= 0.55:
        risk_flags += 1
        notes.append(f"⚠️ 平均兩兩相關係數偏高 ({avg_corr:.2f})，標的間同漲同跌程度明顯。")
    elif avg_corr <= 0.35:
        notes.append(f"✅ 平均兩兩相關係數健康 ({avg_corr:.2f})，具備實質分散效果。")
    else:
        notes.append(f"🟡 平均兩兩相關係數中等 ({avg_corr:.2f})，屬常態同市場分散水準。")

    if pc1_ratio >= 0.55:
        risk_flags += 1
        notes.append(
            f"⚠️ PCA 第一主成分解釋 {pc1_ratio:.1%} 波動：{n_assets} 檔標的實際僅相當於 {eff_n_bets:.1f} 個獨立押注（偽分散警示）。"
        )
    else:
        notes.append(
            f"✅ PCA 第一主成分解釋 {pc1_ratio:.1%} 波動：{n_assets} 檔標的等效於 {eff_n_bets:.1f} 個獨立風險押注。"
        )

    if top_sector_share >= 0.50 and n_assets >= 3:
        risk_flags += 1
        notes.append(f"⚠️ 單一產業「{top_sector}」佔比達 {top_sector_share:.1%}，需留意板塊系統性回檔風險。")
    elif top_sector:
        notes.append(f"✅ 最大單一產業「{top_sector}」佔比 {top_sector_share:.1%}，無過度單押單一板塊。")

    if risk_flags >= 2:
        health_level = "CONCENTRATED"
    elif risk_flags == 1:
        health_level = "MODERATE"
    else:
        health_level = "HEALTHY"

    corr_dict = {
        t_row: {t_col: round(float(corr_np[i, j]), 3) for j, t_col in enumerate(tickers)}
        for i, t_row in enumerate(tickers)
    }

    return DiversificationDiagnostics(
        universe_size=n_assets,
        aligned_days=aligned_days,
        tickers=tickers,
        avg_pairwise_corr=round(avg_corr, 4),
        max_pairwise_corr=round(max_corr, 4),
        max_corr_pair=max_pair,
        min_pairwise_corr=round(min_corr, 4),
        min_corr_pair=min_pair,
        pc1_variance_ratio=round(pc1_ratio, 4),
        effective_n_bets=round(eff_n_bets, 2),
        diversification_ratio_pct=round(div_ratio_pct, 1),
        top_sector=top_sector,
        top_sector_share=round(top_sector_share, 4),
        sector_hhi=round(sector_hhi, 4),
        sector_breakdown=sector_rows,
        corr_matrix=corr_dict,
        health_level=health_level,
        summary_notes=notes,
    )


# ---------------------------------------------------------------------------
# 2. Circular Moving-Block Bootstrap Worst-Case Drawdown Stress Test
# ---------------------------------------------------------------------------

def _calc_path_stats(daily_rets: np.ndarray, rf_annual: float = 0.0) -> Tuple[float, float, float]:
    """Return (cagr, mdd, sharpe) for a 1D array of simple daily returns."""
    n = len(daily_rets)
    if n == 0:
        return 0.0, 0.0, 0.0
    eq = np.cumprod(1.0 + daily_rets)
    years = n / 252.0
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if (years > 0 and eq[-1] > 0) else -1.0
    eq_full = np.concatenate([[1.0], eq])
    running_max = np.maximum.accumulate(eq_full)
    mdd = float(np.min((eq_full - running_max) / running_max))
    vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if n > 1 else 0.0
    mean_ann = float(np.mean(daily_rets) * 252.0)
    sharpe = (mean_ann - rf_annual) / vol if vol > 1e-12 else 0.0
    return cagr, mdd, sharpe


def run_block_bootstrap_stress_test(
    report: WalkForwardReport,
    block_size: int = 21,
    n_simulations: int = 1000,
    seed: int = 42,
) -> BootstrapStressReport:
    """Run circular moving-block bootstrap on Walk-Forward daily net returns."""
    if not report.equity_curve or len(report.equity_curve) < 40:
        return BootstrapStressReport(
            trading_days=len(report.equity_curve),
            block_size=block_size,
            n_simulations=0,
            observed_cagr=0.0,
            observed_mdd=0.0,
            observed_sharpe=0.0,
            boot_mdd_p50=0.0,
            boot_mdd_p75=0.0,
            boot_mdd_p90=0.0,
            boot_mdd_p95=0.0,
            boot_mdd_p99=0.0,
            mdd_p95_multiplier=1.0,
            boot_cagr_p05=0.0,
            boot_cagr_p50=0.0,
            boot_cagr_p95=0.0,
            prob_positive_cagr=0.0,
            stress_verdict="歷史交易日數不足（需 >= 40 日），無法執行重採樣壓力測試。",
        )

    eq = np.asarray([p.strategy_equity for p in report.equity_curve], dtype=np.float64)
    prev_eq = np.concatenate([[1.0], eq[:-1]])
    daily_rets = np.where(prev_eq > 0, (eq / prev_eq) - 1.0, 0.0)
    n = len(daily_rets)
    rf_annual = 0.015 if report.market == "TW" else 0.04
    obs_cagr, obs_mdd, obs_sharpe = _calc_path_stats(daily_rets, rf_annual=rf_annual)

    eff_block = max(5, min(int(block_size), n // 3))
    n_blocks = int(np.ceil(n / eff_block))
    rng = np.random.default_rng(seed)

    # Circular wrap so every day has equal sampling probability
    wrapped = np.concatenate([daily_rets, daily_rets[: eff_block - 1]])
    offsets = np.arange(eff_block)[None, :]  # (1, eff_block)

    sim_mdds = np.empty(n_simulations, dtype=np.float64)
    sim_cagrs = np.empty(n_simulations, dtype=np.float64)
    years = n / 252.0

    # Vectorized in batches of 200 to keep memory tiny even on 1 GB cloud instances
    batch_size = 200
    for start_i in range(0, n_simulations, batch_size):
        b_cnt = min(batch_size, n_simulations - start_i)
        starts = rng.integers(0, n, size=(b_cnt, n_blocks))
        # Gather blocks: (b_cnt, n_blocks, eff_block) -> reshape (b_cnt, n_blocks * eff_block) -> slice [:n]
        idx_mat = starts[:, :, None] + offsets[None, :, :]
        sampled = wrapped[idx_mat].reshape(b_cnt, -1)[:, :n]

        eq_paths = np.cumprod(1.0 + sampled, axis=1)
        end_eq = eq_paths[:, -1]
        sim_cagrs[start_i : start_i + b_cnt] = np.where(
            end_eq > 0, np.power(end_eq, 1.0 / years) - 1.0, -1.0
        )

        eq_with_init = np.concatenate([np.ones((b_cnt, 1), dtype=np.float64), eq_paths], axis=1)
        run_max = np.maximum.accumulate(eq_with_init, axis=1)
        dds = (eq_with_init - run_max) / run_max
        sim_mdds[start_i : start_i + b_cnt] = np.min(dds, axis=1)

    # Note: MDD is negative (e.g. -0.25 is worse than -0.15), so "95% worst" is the 5th percentile
    mdd_p50 = float(np.percentile(sim_mdds, 50))
    mdd_p75 = float(np.percentile(sim_mdds, 25))
    mdd_p90 = float(np.percentile(sim_mdds, 10))
    mdd_p95 = float(np.percentile(sim_mdds, 5))
    mdd_p99 = float(np.percentile(sim_mdds, 1))
    mdd_mult = abs(mdd_p95 / obs_mdd) if abs(obs_mdd) > 1e-6 else 1.0

    cagr_p05 = float(np.percentile(sim_cagrs, 5))
    cagr_p50 = float(np.percentile(sim_cagrs, 50))
    cagr_p95 = float(np.percentile(sim_cagrs, 95))
    prob_pos = float(np.mean(sim_cagrs > 0.0))

    if prob_pos >= 0.90 and mdd_p95 > -0.30:
        verdict = (
            f"🟢 壓力體檢穩健：{n_simulations:,} 次區塊重採樣中 {prob_pos:.1%} 路徑年化為正，"
            f"95% 最壞回撤 {mdd_p95:.1%}（為歷史回撤的 {mdd_mult:.2f} 倍），具備良好實盤容錯空間。"
        )
    elif prob_pos >= 0.75:
        verdict = (
            f"🟡 壓力體檢中等：{prob_pos:.1%} 路徑年化為正，但 95% 倒楣路徑回撤可達 {mdd_p95:.1%}（歷史的 {mdd_mult:.2f} 倍），"
            f"建議實盤依此深度預留心理與資金緩衝。"
        )
    else:
        verdict = (
            f"🔴 壓力體檢警戒：僅 {prob_pos:.1%} 路徑年化為正，95% 倒楣路徑回撤達 {mdd_p95:.1%}，"
            f"策略對運氣路徑高度敏感，請勿重倉投入。"
        )

    return BootstrapStressReport(
        trading_days=n,
        block_size=eff_block,
        n_simulations=n_simulations,
        observed_cagr=round(obs_cagr, 6),
        observed_mdd=round(obs_mdd, 6),
        observed_sharpe=round(obs_sharpe, 3),
        boot_mdd_p50=round(mdd_p50, 6),
        boot_mdd_p75=round(mdd_p75, 6),
        boot_mdd_p90=round(mdd_p90, 6),
        boot_mdd_p95=round(mdd_p95, 6),
        boot_mdd_p99=round(mdd_p99, 6),
        mdd_p95_multiplier=round(mdd_mult, 2),
        boot_cagr_p05=round(cagr_p05, 6),
        boot_cagr_p50=round(cagr_p50, 6),
        boot_cagr_p95=round(cagr_p95, 6),
        prob_positive_cagr=round(prob_pos, 4),
        simulated_mdds=[round(float(x), 5) for x in sim_mdds],
        simulated_cagrs=[round(float(x), 5) for x in sim_cagrs],
        stress_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# 3. Parameter Plateau Neighborhood Sensitivity Check (3x3 Grid)
# ---------------------------------------------------------------------------

def _build_holding_neighbors(base_h: int) -> List[int]:
    if base_h <= 25:
        vals = [max(10, base_h - 7), base_h, base_h + 10]
    elif base_h <= 70:
        vals = [max(21, base_h - 21), base_h, base_h + 21]
    else:
        vals = [max(42, base_h - 42), base_h, base_h + 42]
    return sorted(set(vals))


def _build_alpha_neighbors(base_alpha: float) -> List[float]:
    candidates = [round(max(0.01, base_alpha / 2.0), 3), round(base_alpha, 3), round(min(0.15, base_alpha * 2.0), 3)]
    return sorted(set(candidates))


def run_parameter_plateau_check(
    asset_bundles: Dict[str, StockRawBundle],
    benchmark_bundle: StockRawBundle,
    base_config: WalkForwardConfig,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> ParameterPlateauReport:
    """Evaluate a compact 3x3 neighborhood around (holding_days, significance_level).

    Strictly for checking whether performance sits on a stable plateau vs. an overfitted spike.
    """

    def _report(pct: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, float(pct))), msg)

    h_grid = _build_holding_neighbors(base_config.holding_days)
    a_grid = _build_alpha_neighbors(base_config.significance_level)
    total_cells = max(1, len(h_grid) * len(a_grid))

    # Preload fundamental caches ONCE across all 9 grid evaluations
    sec_facts_cache: Dict[str, Optional[dict]] = {}
    yf_preload_cache: Dict[str, object] = {}
    if base_config.use_fundamental_composite_gate and base_config.asset_mode == "STOCK":
        from services.fundamental_fetcher import (
            PreloadedYFTicker,
            _fetch_sec_company_facts,
            preload_yf_ticker_data,
        )

        _report(0.04, f"預載 {len(asset_bundles)} 檔歷史財報快照（供 9 組參數共用）...")
        if base_config.market == "US":
            _sec_dir = settings.CACHE_DIR / "sec_edgar_wf"
            for sym in asset_bundles.keys():
                try:
                    sec_facts_cache[sym] = _fetch_sec_company_facts(sym, cache_dir=_sec_dir)
                except Exception:
                    sec_facts_cache[sym] = None
                if sec_facts_cache[sym] is None:
                    yf_preload_cache[sym] = PreloadedYFTicker(sym, fetch=False)
        else:
            for sym in asset_bundles.keys():
                yf_preload_cache[sym] = preload_yf_ticker_data(sym)

    cells: List[PlateauCell] = []
    base_sharpe = 0.0
    step_idx = 0
    for h in h_grid:
        for a in a_grid:
            step_idx += 1
            is_base = (h == base_config.holding_days) and (abs(a - base_config.significance_level) < 1e-6)
            base_tag = "（★ 基準設定）" if is_base else ""
            _report(
                0.08 + 0.88 * ((step_idx - 1) / total_cells),
                f"正在驗證第 {step_idx}/{total_cells} 組參數：持有期 H={h} 交易日 × 顯著水準 α={a:.3f} {base_tag}...",
            )
            cfg = base_config.model_copy(update={"holding_days": h, "significance_level": a})
            rep = run_strict_walk_forward_backtest(
                asset_bundles=asset_bundles,
                benchmark_bundle=benchmark_bundle,
                config=cfg,
                preloaded_sec_facts=sec_facts_cache,
                preloaded_yf_cache=yf_preload_cache,
            )
            fm = rep.full_metrics
            oos_cagr = rep.out_of_sample_metrics.net_cagr if rep.out_of_sample_metrics else fm.net_cagr
            if is_base:
                base_sharpe = fm.sharpe_ratio
            cells.append(
                PlateauCell(
                    holding_days=h,
                    significance_level=a,
                    is_base=is_base,
                    full_cagr=fm.net_cagr,
                    oos_cagr=oos_cagr,
                    sharpe=fm.sharpe_ratio,
                    mdd=fm.max_drawdown,
                    calmar=fm.calmar_ratio,
                    trade_count=fm.trade_count,
                )
            )
            _report(
                0.08 + 0.88 * (step_idx / total_cells),
                f"已完成第 {step_idx}/{total_cells} 組（H={h} 日 / α={a:.3f} → 年化 {fm.net_cagr:+.2%}、夏普 {fm.sharpe_ratio:.2f}）",
            )
    _report(1.0, f"3×3 參數高原敏感度檢驗完成！（共評估 {len(cells)} 組鄰近參數）")

    sharpes = np.asarray([c.sharpe for c in cells], dtype=np.float64)
    pos_oos_ratio = float(np.mean([c.oos_cagr > 0.0 for c in cells])) if cells else 0.0
    med_sharpe = float(np.median(sharpes)) if len(sharpes) > 0 else 0.0
    std_sharpe = float(np.std(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0

    # Plateau check: high positive OOS share AND base Sharpe not far above neighborhood median
    spike_gap = base_sharpe - med_sharpe
    if pos_oos_ratio >= 0.75 and med_sharpe >= 0.6 and spike_gap <= 0.35:
        verdict = (
            f"🟢 高原穩健（非過擬合針尖）：鄰近 {len(cells)} 組參數中有 {pos_oos_ratio:.0%} 樣本外年化為正，"
            f"中位數夏普 {med_sharpe:.2f}（基準 {base_sharpe:.2f}，落差 {spike_gap:+.2f}），參數微小變動仍能維持績效。"
        )
    elif pos_oos_ratio >= 0.55 and med_sharpe > 0.2:
        verdict = (
            f"🟡 中度敏感：{pos_oos_ratio:.0%} 鄰近參數樣本外為正，中位數夏普 {med_sharpe:.2f}（基準 {base_sharpe:.2f}），"
            f"建議維持預設參數觀察，切勿依單一最高格調參。"
        )
    else:
        verdict = (
            f"🔴 針尖警示：僅 {pos_oos_ratio:.0%} 鄰近參數樣本外為正（中位數夏普 {med_sharpe:.2f} vs 基準 {base_sharpe:.2f}），"
            f"策略對參數高度敏感，存在過擬合疑慮。"
        )

    return ParameterPlateauReport(
        base_holding_days=base_config.holding_days,
        base_alpha=base_config.significance_level,
        holding_grid=h_grid,
        alpha_grid=a_grid,
        cells=cells,
        positive_oos_ratio=round(pos_oos_ratio, 4),
        median_sharpe=round(med_sharpe, 3),
        base_sharpe=round(base_sharpe, 3),
        sharpe_std=round(std_sharpe, 3),
        plateau_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# 4. Live Idle Capital Allocation Calculator (Tab 1 Practical Execution Tool)
# ---------------------------------------------------------------------------

class CapitalAllocationRow(BaseModel):
    ticker: str
    name: str
    quant_score: float
    ewma_volatility: float
    raw_weight: float
    applied_weight: float
    allocated_amount: float
    latest_close: Optional[float] = None
    estimated_shares: Optional[float] = None


class CapitalAllocationPlan(BaseModel):
    market: str
    currency_symbol: str
    total_capital: float
    mode: str  # "vol_target" | "full_invest"
    total_allocated_weight: float
    total_allocated_amount: float
    remaining_cash: float
    remaining_cash_pct: float
    rows: List[CapitalAllocationRow] = Field(default_factory=list)


def compute_idle_capital_allocation(
    quant_results: Sequence[object],
    total_capital: float,
    market: str,
    mode: str = "vol_target",
    name_map: Optional[Dict[str, str]] = None,
    price_map: Optional[Dict[str, float]] = None,
    risk_multiplier: float = 1.0,
) -> CapitalAllocationPlan:
    """Compute exact per-ticker dollar & share allocation from passed QuantCheckResults.

    In ``vol_target`` mode, strictly honors ``risk_multiplier`` (BULL=1.0, SIDEWAYS=0.5, BEAR=0.0)
    so it stays 100% consistent with ``tranche_ui.py`` and ``regime_filter.py``.
    """
    cap = max(0.0, float(total_capital))
    curr = "NT$" if market == "TW" else "US$"
    names = name_map or {}
    prices = price_map or {}
    budget_cap = max(0.0, min(1.0, float(risk_multiplier)))

    passed = [
        q
        for q in quant_results
        if getattr(q, "is_statistically_submartingale", False)
        and float(getattr(q, "target_vol_weight", 0.0) or 0.0) > 0.0
    ]
    passed.sort(key=lambda q: float(getattr(q, "target_vol_weight", 0.0) or 0.0), reverse=True)

    raw_sum = sum(float(getattr(q, "target_vol_weight", 0.0) or 0.0) for q in passed)
    if mode == "full_invest" and raw_sum > 1e-9:
        scale = 1.0 / raw_sum
    elif raw_sum > budget_cap and raw_sum > 1e-9:
        scale = budget_cap / raw_sum
    else:
        scale = 1.0

    rows: List[CapitalAllocationRow] = []
    total_alloc_amt = 0.0
    total_alloc_w = 0.0
    for q in passed:
        t = str(getattr(q, "ticker", ""))
        raw_w = float(getattr(q, "target_vol_weight", 0.0) or 0.0)
        app_w = raw_w * scale
        amt = cap * app_w
        if market == "TW":
            amt = round(amt, 0)
        else:
            amt = round(amt, 2)
        px = prices.get(t)
        est_shares: Optional[float] = None
        if px is not None and px > 0.0 and amt > 0.0:
            est_shares = float(int(amt // px)) if market == "TW" else round(amt / px, 4)

        total_alloc_amt += amt
        total_alloc_w += app_w
        ewma_v = getattr(q, "ewma_volatility", None)
        vol_val = float(ewma_v) if ewma_v is not None else float(getattr(q, "annualized_volatility", 0.0) or 0.0)
        rows.append(
            CapitalAllocationRow(
                ticker=t,
                name=names.get(t, t),
                quant_score=round(float(getattr(q, "quant_score", 0.0) or 0.0), 1),
                ewma_volatility=round(vol_val, 4),
                raw_weight=round(raw_w, 4),
                applied_weight=round(app_w, 4),
                allocated_amount=amt,
                latest_close=round(px, 2) if px is not None and px > 0 else None,
                estimated_shares=est_shares,
            )
        )

    rem_cash = max(0.0, cap - total_alloc_amt)
    rem_cash = round(rem_cash, 0) if market == "TW" else round(rem_cash, 2)
    rem_pct = (rem_cash / cap) if cap > 0.0 else 0.0

    return CapitalAllocationPlan(
        market=market,
        currency_symbol=curr,
        total_capital=cap,
        mode=mode,
        total_allocated_weight=round(min(1.0, total_alloc_w), 4),
        total_allocated_amount=round(total_alloc_amt, 0 if market == "TW" else 2),
        remaining_cash=rem_cash,
        remaining_cash_pct=round(rem_pct, 4),
        rows=rows,
    )


# ---------------------------------------------------------------------------
# 5. Deflated Sharpe Ratio (DSR — Bailey & Lopez de Prado, 2014)
# ---------------------------------------------------------------------------

_EULER_MASCHERONI = 0.5772156649015329


class DeflatedSharpeResult(BaseModel):
    """Multiple-testing & non-normality adjusted Deflated Sharpe Ratio (DSR)."""

    dsr_probability: float  # 0.0 ~ 1.0
    observed_sharpe_ann: float
    hurdle_sharpe_ann: float
    n_trials: int
    trading_days: int
    skewness: float
    kurtosis: float
    badge: str  # "🟢 嚴格通過" | "🟡 優於均值" | "🔴 運氣疑慮"


def estimate_dsr_from_summary(
    annualized_sharpe: float,
    trading_days: int,
    n_trials: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> DeflatedSharpeResult:
    """Compute Deflated Sharpe Ratio from summary statistics (Bailey & Lopez de Prado 2014)."""
    t_obs = max(30, int(trading_days))
    n_eff = max(2, int(n_trials))
    sr_daily = float(annualized_sharpe) / np.sqrt(252.0)

    # Expected maximum daily Sharpe under H0 after n_eff independent trials (Eq. 8)
    z1 = float(scipy_norm.ppf(1.0 - 1.0 / n_eff))
    z2 = float(scipy_norm.ppf(1.0 - 1.0 / (n_eff * np.e)))
    z_max = (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
    sigma_sr0 = 1.0 / np.sqrt(t_obs - 1.0)
    sr0_daily = sigma_sr0 * z_max
    hurdle_ann = sr0_daily * np.sqrt(252.0)

    # Non-normality variance adjustment (Eq. 2)
    denom_sq = 1.0 - float(skewness) * sr_daily + ((float(kurtosis) - 1.0) / 4.0) * (sr_daily ** 2)
    denom = float(np.sqrt(max(1e-12, denom_sq)))
    z_dsr = ((sr_daily - sr0_daily) * np.sqrt(t_obs - 1.0)) / denom
    dsr_prob = float(scipy_norm.cdf(z_dsr))

    if dsr_prob >= 0.95:
        badge = "🟢 嚴格通過"
    elif dsr_prob >= 0.50:
        badge = "🟡 優於均值"
    else:
        badge = "🔴 運氣疑慮"

    return DeflatedSharpeResult(
        dsr_probability=round(dsr_prob, 4),
        observed_sharpe_ann=round(float(annualized_sharpe), 3),
        hurdle_sharpe_ann=round(float(hurdle_ann), 3),
        n_trials=n_eff,
        trading_days=t_obs,
        skewness=round(float(skewness), 3),
        kurtosis=round(float(kurtosis), 3),
        badge=badge,
    )


def compute_deflated_sharpe_ratio(
    daily_net_returns: Sequence[float] | np.ndarray,
    n_trials: int,
    rf_annual: float = 0.0,
) -> DeflatedSharpeResult:
    """Compute exact Deflated Sharpe Ratio directly from a daily net return series."""
    arr = np.asarray(daily_net_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_obs = len(arr)
    if t_obs < 30:
        return estimate_dsr_from_summary(
            annualized_sharpe=0.0, trading_days=max(30, t_obs), n_trials=n_trials
        )

    excess = arr - (rf_annual / 252.0)
    std_d = float(np.std(excess, ddof=1))
    sr_ann = (float(np.mean(excess)) / std_d) * np.sqrt(252.0) if std_d > 1e-12 else 0.0
    sk = float(scipy_skew(excess, bias=False)) if std_d > 1e-12 else 0.0
    ku = float(scipy_kurtosis(excess, fisher=False, bias=False)) if std_d > 1e-12 else 3.0
    return estimate_dsr_from_summary(
        annualized_sharpe=sr_ann,
        trading_days=t_obs,
        n_trials=n_trials,
        skewness=sk,
        kurtosis=ku,
    )


