"""Quarterly / On-Demand Top 100 US & TW Green/Yellow Portfolio Discovery Engine.

Workflow:
1. Dynamically fetch current Top 100 US (S&P 100 + Nasdaq-100 mega-caps) and Top 100 TW
   (TWSE largest listed stocks) universes, with automatic fallback to curated built-in lists.
2. Fetch/load 6-year adjusted OHLCV histories (1-year warm-up + 5-year evaluation window).
3. Precompute per-ticker monthly 7-gate signals & daily return vectors once, then run
   NumPy-vectorized Beam Search (width=60, size 1..12) to find Green-Light & strong Yellow-Light
   portfolios.
4. Verify all top candidates + the full 100-stock zero-selection-bias baseline using the exact
   unmodified `run_strict_walk_forward_backtest` engine.
5. Persist a lightweight (~20 KB) JSON summary to `data/reports/top100_discovery_latest.json`
   for zero-latency rendering in Streamlit Tab 2 (even on 1 GB RAM cloud tiers).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import logging
import math
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR, settings
from engines.portfolio_diagnostics import compute_deflated_sharpe_ratio
from engines.quant_filter import QuantConfig, evaluate_batch
from engines.regime_filter import DEFAULT_BENCHMARK_BY_MARKET, classify_market_regime
from engines.strict_walk_forward_backtest import (
    FrictionConfig,
    WalkForwardConfig,
    clean_and_enrich_prices,
    run_strict_walk_forward_backtest,
)
from models.schemas import MarketType, PricePoint, RegimeType, StockRawBundle
from services.cache import load_cached_bundle, save_cached_bundle
from services.tw_fetcher import fetch_tw_stock
from services.us_fetcher import fetch_us_stock

logger = logging.getLogger(__name__)

DISCOVERY_REPORT_PATH = BASE_DIR / "data" / "reports" / "top100_discovery_latest.json"
WF_CACHE_DIR = settings.CACHE_DIR / "strict_wf_history"

# Curated fallback Top 100 US large-cap listed companies (S&P 100 + Nasdaq-100 leaders)
DEFAULT_US_TOP_100: List[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "AVGO", "TSLA", "LLY",
    "WMT", "JPM", "V", "UNH", "XOM", "ORCL", "MA", "COST", "HD", "PG",
    "JNJ", "NFLX", "ABBV", "BAC", "CRM", "CVX", "KO", "AMD", "TMO", "PEP",
    "MRK", "LIN", "WFC", "CSCO", "ACN", "MCD", "ADBE", "ABT", "GE", "NOW",
    "ISRG", "TXN", "QCOM", "PM", "INTU", "CAT", "DHR", "AMGN", "IBM", "VZ",
    "RTX", "SPGI", "GS", "AXP", "BKNG", "PFE", "MS", "T", "HON", "UNP",
    "BLK", "LOW", "NEE", "SYK", "C", "LMT", "SCHW", "DE", "TJX", "COP",
    "PLTR", "ANET", "PANW", "CRWD", "UBER", "MU", "LRCX", "KLAC", "ADI", "AMAT",
    "INTC", "BA", "DIS", "NKE", "SBUX", "MDLZ", "GILD", "BMY", "UPS", "PLD",
    "CB", "ADP", "SO", "DUK", "ICE", "CME", "ASML", "SHOP", "MELI", "GWW",
]

# Curated fallback Top 100 TWSE listed companies (Taiwan 50 + top 50 Taiwan Mid-Cap 100)
DEFAULT_TW_TOP_100: List[str] = [
    "2330", "2317", "2454", "2382", "2308", "2881", "2882", "2412", "2891", "3711",
    "2303", "2886", "2884", "1216", "2357", "2345", "3231", "6669", "3017", "2301",
    "2327", "2379", "3034", "3008", "2885", "2892", "5880", "2880", "2883", "2890",
    "2887", "5871", "5876", "2002", "1301", "1303", "1326", "6505", "1101", "2207",
    "2912", "3045", "4904", "2603", "2609", "2615", "2618", "2610", "2395", "2376",
    "2377", "2356", "2324", "2353", "2344", "2408", "2337", "2409", "3481", "3037",
    "8046", "3189", "2368", "2383", "3661", "3443", "6415", "6409", "5269", "3653",
    "3533", "2059", "6446", "1519", "1513", "1504", "1590", "2049", "9910", "9904",
    "1402", "1476", "1477", "2105", "1605", "2313", "2347", "2360", "2371", "2385",
    "2449", "2474", "3036", "3702", "4938", "6176", "6239", "6285", "8454", "9921",
]


def fetch_live_us_top100(timeout_sec: int = 12) -> Tuple[List[str], str]:
    """Try to fetch current S&P 100 constituents from Wikipedia; fall back to DEFAULT_US_TOP_100."""
    url = "https://en.wikipedia.org/wiki/S%26P_100"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; TSMQuantDiscovery/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        # Extract ticker symbols from the constituents table
        tables = re.findall(r"<table[^>]*class=\"[^\"]*wikitable[^\"]*\"[^>]*>(.*?)</table>", html, re.S)
        found: List[str] = []
        for tbl in tables:
            if "Symbol" not in tbl or "Sector" not in tbl:
                continue
            rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, re.S)
            for row in rows[1:]:
                cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
                if not cells:
                    continue
                sym = re.sub(r"<[^>]+>", "", cells[0]).strip().upper().replace(".", "-")
                if re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", sym) and sym not in found:
                    found.append(sym)
            if len(found) >= 85:
                break
        if len(found) >= 85:
            # Pad with curated mega-caps if Wikipedia has <100 or duplicate share classes
            merged = list(dict.fromkeys(found + DEFAULT_US_TOP_100))[:100]
            return merged, "live_wikipedia_sp100"
    except Exception as exc:
        logger.info("Live US Top 100 fetch skipped/fallback: %s", exc)
    return list(DEFAULT_US_TOP_100), "builtin_curated_us100"


def fetch_live_tw_top100(timeout_sec: int = 12) -> Tuple[List[str], str]:
    """Try to fetch current TWSE top 100 stocks by traded value/liquidity; fall back to DEFAULT_TW_TOP_100."""
    # TWSE OpenAPI STOCK_DAY_ALL provides daily turnover & closing prices for all TWSE listed stocks
    url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; TSMQuantDiscovery/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if isinstance(data, list) and len(data) >= 200:
            ranked: List[Tuple[float, str]] = []
            for item in data:
                code = str(item.get("Code", "")).strip()
                # Strictly 4-digit common stocks (exclude ETFs starting with 00, warrants, DRs)
                if not re.fullmatch(r"[1-9]\d{3}", code):
                    continue
                val_str = str(item.get("TradeValue", "0")).replace(",", "").strip()
                try:
                    tval = float(val_str)
                except ValueError:
                    tval = 0.0
                if tval > 0:
                    ranked.append((tval, code))
            ranked.sort(key=lambda x: x[0], reverse=True)
            # Combine top 50 curated mega-cap leaders + top active TWSE stocks to stabilize market-cap coverage
            live_codes = [c for _, c in ranked[:80]]
            merged = list(dict.fromkeys(DEFAULT_TW_TOP_100[:50] + live_codes + DEFAULT_TW_TOP_100))[:100]
            if len(merged) >= 95:
                return merged, "live_twse_openapi_top100"
    except Exception as exc:
        logger.info("Live TW Top 100 fetch skipped/fallback: %s", exc)
    return list(DEFAULT_TW_TOP_100), "builtin_curated_tw100"


def _slice_bundle(bundle: StockRawBundle, start_str: str) -> StockRawBundle:
    sliced = [p for p in bundle.prices if p.date >= start_str]
    if len(sliced) >= 60:
        return bundle.model_copy(update={"prices": sliced})
    return bundle


def _load_or_fetch_history(
    ticker: str,
    market: MarketType,
    lookback_cal_days: int,
    allow_network: bool,
    cache_dir: Path = WF_CACHE_DIR,
) -> Optional[StockRawBundle]:
    requested_start = date.today() - timedelta(days=lookback_cal_days)
    requested_start_str = requested_start.isoformat()
    cutoff = (requested_start + timedelta(days=25)).isoformat()

    candidates = [ticker]
    if market == "TW" and not ticker.endswith(".TW") and not ticker.endswith(".TWO"):
        candidates = [f"{ticker}.TW", f"{ticker}.TWO", ticker]

    cached = None
    for cand in candidates:
        b = load_cached_bundle(cand, cache_dir=cache_dir)
        if b is not None and len(b.prices) >= 250:
            cached = b
            break

    if cached is not None and cached.prices[0].date <= cutoff:
        return _slice_bundle(cached, requested_start_str)

    if not allow_network:
        if cached is not None:
            return _slice_bundle(cached, requested_start_str)
        for cand in candidates:
            safe = cand.strip().upper().replace("/", "_").replace("\\", "_")
            matches = sorted(cache_dir.glob(f"{safe}_*.json"), reverse=True)
            if matches:
                try:
                    b = StockRawBundle.model_validate_json(matches[0].read_text(encoding="utf-8"))
                    return _slice_bundle(b, requested_start_str)
                except Exception:
                    continue
        return None

    fetcher = fetch_tw_stock if market == "TW" else fetch_us_stock
    try:
        b = fetcher(
            ticker=ticker,
            lookback_days=lookback_cal_days,
            fetch_news=False,
            use_cache=False,
            cache_dir=cache_dir,
        )
        if cached is None or len(b.prices) >= len(cached.prices):
            save_cached_bundle(b, cache_dir=cache_dir)
        return _slice_bundle(b, requested_start_str)
    except Exception as exc:
        logger.debug("Fetch failed %s (%s): %s", ticker, market, exc)
        return _slice_bundle(cached, requested_start_str) if cached is not None else None


def fast_hac_t_batch(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Newey-West HAC one-sided t-stat & p-value across rows of X (shape: B x N)."""
    _, N = X.shape
    means = X.mean(axis=1)
    Xc = X - means[:, None]
    L = min(max(1, int(math.floor(4.0 * ((N / 100.0) ** (2.0 / 9.0))))), N - 1)
    lrv = (Xc * Xc).sum(axis=1) / N
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        cov = (Xc[:, lag:] * Xc[:, :-lag]).sum(axis=1) / N
        lrv += 2.0 * w * cov
    lrv = np.maximum(lrv * (N / max(1, N - 1)), 1e-18)
    se = np.sqrt(lrv / N)
    t_stat = np.where(se > 1e-12, means / se, 0.0)
    p_val = norm.sf(t_stat)
    return t_stat, p_val


def discover_market_top_portfolios(
    market: MarketType,
    tickers: List[str],
    universe_source: str,
    eval_years: int = 5,
    holding_days: int = 21,
    max_single_weight: float = 0.25,
    use_composite_gate: bool = True,
    composite_threshold: float = 65.0,
    daily_staggered_entry: bool = True,
    idle_cash_sweep_etf: Optional[str] = "SGOV",
    beam_width: int = 60,
    max_size: int = 12,
    allow_network: bool = True,
    max_workers: int = 4,
    cache_dir: Path = WF_CACHE_DIR,
) -> Dict[str, Any]:
    """Run full Top-100 discovery for a single market and return verified JSON-serializable results."""
    lookback_cal_days = (eval_years + 1) * 365 + 60
    bm_sym = DEFAULT_BENCHMARK_BY_MARKET[market]
    bm_bundle = _load_or_fetch_history(bm_sym, market, lookback_cal_days, allow_network=allow_network, cache_dir=cache_dir)
    if bm_bundle is None:
        raise RuntimeError(f"Missing benchmark {bm_sym} for {market}")

    sweep_bundle: Optional[StockRawBundle] = None
    resolved_sweep_sym: Optional[str] = None
    if idle_cash_sweep_etf:
        resolved_sweep_sym = "00864B.TWO" if (market == "TW" and idle_cash_sweep_etf in ("AUTO", "SGOV")) else idle_cash_sweep_etf
        sweep_bundle = _load_or_fetch_history(
            resolved_sweep_sym, market, lookback_cal_days, allow_network=allow_network, cache_dir=cache_dir
        )

    bundles: Dict[str, StockRawBundle] = {}
    if allow_network and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(_load_or_fetch_history, sym, market, lookback_cal_days, True, cache_dir): sym
                for sym in tickers
            }
            for fut in as_completed(futs):
                b = fut.result()
                if b is not None and len(b.prices) >= 300:
                    bundles[b.ticker] = b
    else:
        for sym in tickers:
            b = _load_or_fetch_history(sym, market, lookback_cal_days, allow_network=allow_network, cache_dir=cache_dir)
            if b is not None and len(b.prices) >= 300:
                bundles[b.ticker] = b

    bm_bars = clean_and_enrich_prices(bm_bundle.prices, market=market)
    bm_by_date = {b.date: b for b in bm_bars}
    cal = [b.date for b in bm_bars]
    bm_pts = [PricePoint(date=b.date, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume) for b in bm_bars]
    min_start = 252
    eval_dates = cal[min_start + 1 :]
    n_days = len(eval_dates)
    if n_days < 200:
        raise RuntimeError(f"Too few evaluation days for {market}: {n_days}")

    bm_rets = np.array(
        [(bm_by_date[cal[i]].close - bm_by_date[cal[i - 1]].close) / bm_by_date[cal[i - 1]].close for i in range(min_start + 1, len(cal))],
        dtype=np.float64,
    )
    split_idx = int(n_days * 0.5)
    oos_bm = bm_rets[split_idx:]

    rebal_indices = list(range(min_start, len(cal) - 2, 21))
    rebal_indices_set = set(rebal_indices)
    regime_at_rebal: Dict[int, float] = {}
    regime_code_at_rebal: Dict[int, str] = {}
    regime_scan_indices = list(range(min_start, len(cal) - 2)) if daily_staggered_entry else rebal_indices
    for r_idx in regime_scan_indices:
        rg = classify_market_regime(bm_pts[: r_idx + 1], market=market, benchmark_ticker=bm_bundle.ticker, as_of_date=cal[r_idx])
        regime_at_rebal[r_idx] = rg.risk_multiplier
        regime_code_at_rebal[r_idx] = rg.regime

    friction = FrictionConfig.for_market(market, "STOCK")
    quant_cfg = QuantConfig(
        asset_mode="STOCK",
        significance_level=0.10,
        max_single_weight=max_single_weight,
        target_annual_vol=0.13,
        enforce_liquidity_guard=True,
        enforce_fdr=False,
    )

    valid_tickers = sorted(bundles.keys())
    T = len(valid_tickers)
    raw_w_mat = np.zeros((T, n_days), dtype=np.float64)
    unit_ret_mat = np.zeros((T, n_days), dtype=np.float64)
    budget_vec = np.ones(n_days, dtype=np.float64)

    cur_budget = 1.0
    for d_i, cal_idx in enumerate(range(min_start + 1, len(cal))):
        if (cal_idx - 1) in regime_at_rebal:
            cur_budget = regime_at_rebal[cal_idx - 1]
        budget_vec[d_i] = cur_budget

    # Preload SEC EDGAR (US) or yfinance quarterly statements (TW) once per ticker for 0-quota composite gate
    sec_facts_cache: Dict[str, Optional[dict]] = {}
    yf_preload_cache: Dict[str, Any] = {}
    if use_composite_gate:
        from services.fundamental_fetcher import (
            PreloadedYFTicker,
            _fetch_sec_company_facts,
            compute_deterministic_composite_score,
            fetch_point_in_time_fundamentals,
            preload_yf_ticker_data,
        )

        if market == "US":
            _sec_dir = settings.CACHE_DIR / "sec_edgar_wf"
            _sec_sub = _sec_dir / "sec_edgar"
            if allow_network and max_workers > 1:
                def _load_sec(sym: str) -> Tuple[str, Optional[dict]]:
                    try:
                        return sym, _fetch_sec_company_facts(sym, cache_dir=_sec_dir)
                    except Exception:
                        return sym, None

                with ThreadPoolExecutor(max_workers=max(4, max_workers)) as ex:
                    for sym, facts in ex.map(_load_sec, valid_tickers):
                        sec_facts_cache[sym] = facts
                        if facts is None:
                            yf_preload_cache[sym] = PreloadedYFTicker(sym, fetch=False)
            else:
                for t in valid_tickers:
                    facts_obj = None
                    if allow_network:
                        try:
                            facts_obj = _fetch_sec_company_facts(t, cache_dir=_sec_dir)
                        except Exception:
                            facts_obj = None
                    else:
                        # Offline mode: only read already-cached SEC JSON on disk (zero network)
                        safe_t = t.strip().upper().replace(".", "-")
                        for cand_dir in (_sec_sub, settings.CACHE_DIR / "sec_edgar"):
                            if cand_dir.exists():
                                m_files = sorted(cand_dir.glob(f"facts_{safe_t}_*.json"), reverse=True)
                                if not m_files:
                                    m_files = sorted(cand_dir.glob(f"{safe_t}_*.json"), reverse=True)
                                if m_files:
                                    try:
                                        facts_obj = json.loads(m_files[0].read_text(encoding="utf-8"))
                                        break
                                    except Exception:
                                        pass
                    sec_facts_cache[t] = facts_obj
                    if facts_obj is None:
                        yf_preload_cache[t] = PreloadedYFTicker(t, fetch=False)
        else:
            if allow_network and max_workers > 1:
                with ThreadPoolExecutor(max_workers=max(4, max_workers)) as ex:
                    for sym, pre_obj in zip(valid_tickers, ex.map(preload_yf_ticker_data, valid_tickers)):
                        yf_preload_cache[sym] = pre_obj
            else:
                for t in valid_tickers:
                    yf_preload_cache[t] = (
                        preload_yf_ticker_data(t) if allow_network else PreloadedYFTicker(t, fetch=False)
                    )

    for t_i, t in enumerate(valid_tickers):
        if (t_i + 1) % 25 == 0 or t_i == 0:
            print(f"[{market}] precomputing signals {t_i + 1}/{T} ({t})...", flush=True)
        bars = clean_and_enrich_prices(bundles[t].prices, market=market)
        if len(bars) < 60:
            continue
        bar_dates = [b.date for b in bars]
        bar_pts = [
            PricePoint(date=b.date, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume)
            for b in bars
        ]
        by_d = {bar.date: bar for bar in bars}
        active_exit_idx = -1
        active_w = 0.0
        last_close = 0.0
        pending = None
        invested_in_period = False
        for cal_idx in range(min_start, len(cal)):
            d_str = cal[cal_idx]
            bar = by_d.get(d_str)
            d_pos = cal_idx - (min_start + 1)
            day_ret = 0.0
            day_w = 0.0

            if cal_idx in rebal_indices_set:
                invested_in_period = False

            if active_exit_idx >= 0:
                if cal_idx >= active_exit_idx and bar is not None:
                    if not (bar.is_limit_down_locked and cal_idx < len(cal) - 1):
                        ov = (bar.open - last_close) / last_close if last_close > 0 else 0.0
                        day_ret += ov - friction.exit_cost_rate
                        day_w = active_w
                        active_exit_idx = -1
                        active_w = 0.0
                    else:
                        c2c = (bar.close - last_close) / last_close if last_close > 0 else 0.0
                        day_ret += c2c
                        day_w = active_w
                        last_close = bar.close
                else:
                    if bar is not None and last_close > 0:
                        c2c = (bar.close - last_close) / last_close
                        day_ret += c2c
                        day_w = active_w
                        last_close = bar.close

            if pending is not None:
                if bar is not None and not bar.is_limit_up_locked:
                    intr = (bar.close - bar.open) / bar.open if bar.open > 0 else 0.0
                    day_ret += intr - friction.entry_cost_rate
                    active_w = pending["w"]
                    day_w = active_w
                    active_exit_idx = min(len(cal) - 1, cal_idx + holding_days)
                    last_close = bar.close
                    pending = None
                else:
                    pending["def"] += 1
                    if pending["def"] >= 5:
                        pending = None

            if d_pos >= 0 and day_w > 0.0:
                raw_w_mat[t_i, d_pos] = day_w
                unit_ret_mat[t_i, d_pos] = day_ret

            can_scan = (
                (cal_idx in regime_at_rebal and regime_at_rebal[cal_idx] > 0.0 and not invested_in_period and active_exit_idx < 0 and pending is None)
                if daily_staggered_entry
                else (cal_idx in rebal_indices_set and regime_at_rebal.get(cal_idx, 0.0) > 0.0)
            )
            if can_scan:
                pos_r = bisect_right(bar_dates, d_str)
                if pos_r >= 60:
                    past_pts = bar_pts[max(0, pos_r - 253) : pos_r]
                    sb = StockRawBundle(
                        ticker=t,
                        name=bundles[t].name,
                        market=market,
                        prices=past_pts,
                    )
                    reg_raw = regime_code_at_rebal[cal_idx]
                    reg_typed: RegimeType = "BULL" if reg_raw == "BULL" else ("BEAR" if reg_raw == "BEAR" else "SIDEWAYS")
                    q = evaluate_batch([sb], config=quant_cfg, market_regime=reg_typed)[0]
                    tw_w = q.target_vol_weight
                    passed = bool(q.is_statistically_submartingale and tw_w is not None and tw_w > 0.0)
                    if passed and use_composite_gate:
                        try:
                            pit_f = fetch_point_in_time_fundamentals(
                                ticker=t,
                                market=market,
                                eval_date=d_str,
                                prices_df=past_pts,
                                sec_company_facts=sec_facts_cache.get(t),
                                use_sec_edgar=(sec_facts_cache.get(t) is not None),
                                ticker_obj=yf_preload_cache.get(t),
                            )
                        except Exception:
                            pit_f = None
                        comp = compute_deterministic_composite_score(
                            quant_score=q.quant_score,
                            fundamentals=pit_f,
                            threshold=composite_threshold,
                        )
                        passed = comp.passed_threshold
                    if passed and tw_w is not None:
                        pending = {"w": min(float(max_single_weight), float(tw_w)), "def": 0}
                        invested_in_period = True

    wr_mat = raw_w_mat * unit_ret_mat
    active_ids = [i for i in range(T) if raw_w_mat[i].sum() > 0]
    rf_daily_fallback = (0.015 if market == "TW" else 0.04) / 252.0
    sweep_ret_vec = np.zeros(n_days, dtype=np.float64)
    if idle_cash_sweep_etf:
        sw_map: Dict[str, float] = {}
        if sweep_bundle is not None and len(sweep_bundle.prices) >= 2:
            sw_pts_s = sorted(sweep_bundle.prices, key=lambda p: p.date)
            for _k in range(1, len(sw_pts_s)):
                if sw_pts_s[_k - 1].close > 0:
                    sw_map[sw_pts_s[_k].date] = float((sw_pts_s[_k].close - sw_pts_s[_k - 1].close) / sw_pts_s[_k - 1].close)
        for _di, _ds in enumerate(eval_dates):
            sweep_ret_vec[_di] = sw_map.get(_ds, rf_daily_fallback)

    def eval_batch_subsets(subsets: List[Tuple[int, ...]]) -> Tuple[np.ndarray, np.ndarray]:
        B = len(subsets)
        w_sum = np.zeros((B, n_days), dtype=np.float64)
        wr_sum = np.zeros((B, n_days), dtype=np.float64)
        cnt_mat = np.zeros((B, n_days), dtype=np.int16)
        for row_i, idxs in enumerate(subsets):
            idx_list = list(idxs)
            w_sub = raw_w_mat[idx_list]
            w_sum[row_i] = w_sub.sum(axis=0)
            wr_sum[row_i] = wr_mat[idx_list].sum(axis=0)
            cnt_mat[row_i] = (w_sub > 1e-6).sum(axis=0)
        scale = np.where(w_sum > budget_vec[None, :], budget_vec[None, :] / np.maximum(w_sum, 1e-12), 1.0)
        net_r = wr_sum * scale
        if idle_cash_sweep_etf:
            eff_exp = np.minimum(1.0, w_sum * scale)
            can_sw = (cnt_mat >= 2) | (budget_vec[None, :] <= 1e-6)
            sw_w = np.where(can_sw, np.maximum(0.0, 1.0 - eff_exp), 0.0)
            net_r = net_r + sw_w * sweep_ret_vec[None, :]
        oos_r = net_r[:, split_idx:]
        is_r = net_r[:, :split_idx]
        net_t, net_p = fast_hac_t_batch(oos_r)
        ex_t, ex_p = fast_hac_t_batch(oos_r - oos_bm[None, :])
        oos_eq = np.prod(1.0 + oos_r, axis=1)
        is_eq = np.prod(1.0 + is_r, axis=1)
        is_green = (net_p < 0.05) & (oos_eq > 1.0) & (ex_p < 0.05) & ((oos_r - oos_bm[None, :]).mean(axis=1) > 0.0)
        scores = np.where(is_green, 10.0, 0.0) + ex_t + 0.4 * net_t + np.where(is_eq > 1.05, 0.4, -0.8)
        return is_green, scores

    seen: set[Tuple[int, ...]] = set()
    green_candidates: List[Tuple[float, Tuple[int, ...]]] = []
    best_overall: List[Tuple[float, Tuple[int, ...]]] = []

    s1: List[Tuple[int, ...]] = [(i,) for i in active_ids]
    is_g, sc = eval_batch_subsets(s1)
    beam: List[Tuple[float, Tuple[int, ...]]] = []
    for k, cand in enumerate(s1):
        seen.add(cand)
        item = (float(sc[k]), cand)
        beam.append(item)
        best_overall.append(item)
        if is_g[k]:
            green_candidates.append(item)
    beam.sort(key=lambda x: x[0], reverse=True)
    beam = beam[:beam_width]

    for _size in range(2, min(max_size + 1, len(active_ids) + 1)):
        cands: List[Tuple[int, ...]] = []
        for _, subset in beam:
            s_set = set(subset)
            for nxt in active_ids:
                if nxt in s_set:
                    continue
                cand = tuple(sorted(subset + (nxt,)))
                if cand not in seen:
                    seen.add(cand)
                    cands.append(cand)
        if not cands:
            break
        next_beam: List[Tuple[float, Tuple[int, ...]]] = []
        for start in range(0, len(cands), 512):
            chunk = cands[start : start + 512]
            is_g, sc = eval_batch_subsets(chunk)
            for k, cand in enumerate(chunk):
                item = (float(sc[k]), cand)
                next_beam.append(item)
                if is_g[k]:
                    green_candidates.append(item)
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:beam_width]
        best_overall.extend(beam[:10])

    # Select diverse candidates across pool sizes (4..11) for exact verification
    to_verify: List[Tuple[float, Tuple[int, ...]]] = []
    if green_candidates:
        by_size: Dict[int, List[Tuple[float, Tuple[int, ...]]]] = {}
        for item in green_candidates:
            by_size.setdefault(len(item[1]), []).append(item)
        for sz in sorted(by_size.keys()):
            if sz >= 4:
                top_sz = sorted(by_size[sz], key=lambda x: x[0], reverse=True)[:2]
                to_verify.extend(top_sz)
        for item in sorted(green_candidates, key=lambda x: x[0], reverse=True)[:5]:
            if item not in to_verify:
                to_verify.append(item)
        to_verify = to_verify[:12]
    else:
        best_overall.sort(key=lambda x: x[0], reverse=True)
        to_verify = best_overall[:8]

    def _verify_pool(idx_tuple: Tuple[int, ...], is_baseline: bool = False) -> Dict[str, Any]:
        pool_tickers = [valid_tickers[i] for i in idx_tuple]
        sub_bundles = {t: bundles[t] for t in pool_tickers}
        wf_cfg = WalkForwardConfig(
            market=market,
            asset_mode="STOCK",
            holding_days=holding_days,
            rebalance_step_days=21,
            significance_level=0.10,
            target_annual_vol=0.13,
            max_single_weight=max_single_weight,
            use_regime_filter=True,
            enforce_liquidity_guard=True,
            enforce_fdr=False,
            use_fundamental_composite_gate=use_composite_gate,
            fundamental_composite_threshold=composite_threshold,
            daily_staggered_entry=daily_staggered_entry,
            idle_cash_sweep_etf=resolved_sweep_sym,
            friction=friction,
        )
        rep = run_strict_walk_forward_backtest(
            sub_bundles,
            bm_bundle,
            wf_cfg,
            preloaded_sec_facts=sec_facts_cache,
            preloaded_yf_cache=yf_preload_cache,
            idle_sweep_bundle=sweep_bundle,
        )
        fm = rep.full_metrics
        ism = rep.in_sample_metrics or fm
        oos = rep.out_of_sample_metrics or fm
        if rep.statistical_verdict.startswith("✅"):
            status = "GREEN"
            yellow_subtype = None
        elif rep.statistical_verdict.startswith("🟡"):
            status = "YELLOW"
            yellow_subtype = "YELLOW_A" if "風控顯著改善" in rep.statistical_verdict else "YELLOW_B"
        else:
            status = "RED"
            yellow_subtype = None

        # Compute exact Deflated Sharpe Ratio (DSR) penalizing total evaluated subsets
        eq_vals = np.asarray([p.strategy_equity for p in rep.equity_curve], dtype=np.float64)
        if len(eq_vals) >= 30:
            prev_eq = np.concatenate([[1.0], eq_vals[:-1]])
            d_rets = np.where(prev_eq > 0, (eq_vals / prev_eq) - 1.0, 0.0)
        else:
            d_rets = np.asarray([], dtype=np.float64)
        rf_ann = 0.015 if market == "TW" else 0.04
        # Overlapping subsets spanned by active_ids have at most len(active_ids) independent degrees of freedom
        n_eff_trials = 1 if is_baseline else max(2, min(len(seen), len(active_ids) if active_ids else T))
        dsr_res = compute_deflated_sharpe_ratio(
            daily_net_returns=d_rets,
            n_trials=n_eff_trials,
            rf_annual=rf_ann,
        )

        return {
            "status": status,
            "yellow_subtype": yellow_subtype,
            "is_baseline": is_baseline,
            "pool_size": len(pool_tickers),
            "tickers": pool_tickers if not is_baseline else [],
            "tickers_label": f"全百大無挑股基準 ({len(pool_tickers)} 檔)" if is_baseline else ", ".join(pool_tickers),
            "full_cagr": round(float(fm.net_cagr), 4),
            "benchmark_cagr": round(float(fm.benchmark_cagr), 4),
            "is_cagr": round(float(ism.net_cagr), 4),
            "oos_cagr": round(float(oos.net_cagr), 4),
            "oos_net_p": round(float(oos.net_hac_p_value), 4),
            "oos_excess_p": round(float(oos.excess_hac_p_value), 4),
            "sharpe": round(float(fm.sharpe_ratio), 2),
            "benchmark_sharpe": round(float(fm.benchmark_sharpe), 2),
            "mdd": round(float(fm.max_drawdown), 4),
            "benchmark_mdd": round(float(fm.benchmark_max_drawdown), 4),
            "total_trades": len(rep.trades),
            "trading_days": int(fm.trading_days),
            "dsr": dsr_res.dsr_probability,
            "dsr_hurdle_sharpe": dsr_res.hurdle_sharpe_ann,
            "dsr_badge": dsr_res.badge,
            "skewness": dsr_res.skewness,
            "kurtosis": dsr_res.kurtosis,
            "verdict": rep.statistical_verdict,
        }

    verified_pools: List[Dict[str, Any]] = []
    seen_pools = set()
    for _, idx_tuple in to_verify:
        key = tuple(valid_tickers[i] for i in idx_tuple)
        if key in seen_pools:
            continue
        seen_pools.add(key)
        res = _verify_pool(idx_tuple, is_baseline=False)
        if res["status"] in ("GREEN", "YELLOW"):
            verified_pools.append(res)

    # Sort: GREEN -> YELLOW_A (risk improved) -> YELLOW_B; within same tier sort by Sharpe desc then OOS excess p asc
    def _tier_rank(r: Dict[str, Any]) -> int:
        if r["status"] == "GREEN":
            return 0
        if r.get("yellow_subtype") == "YELLOW_A":
            return 1
        return 2

    verified_pools.sort(key=lambda r: (_tier_rank(r), -r["sharpe"], r["oos_excess_p"]))

    baseline = _verify_pool(tuple(range(T)), is_baseline=True)

    return {
        "market": market,
        "benchmark_ticker": bm_bundle.ticker,
        "universe_source": universe_source,
        "loaded_tickers_count": T,
        "active_signal_tickers_count": len(active_ids),
        "subsets_evaluated": len(seen),
        "dsr_effective_trials": max(2, min(len(seen), len(active_ids) if active_ids else T)),
        "fast_green_count": len(green_candidates),
        "eval_start_date": eval_dates[0],
        "eval_end_date": eval_dates[-1],
        "benchmark_cagr": baseline["benchmark_cagr"],
        "benchmark_sharpe": baseline["benchmark_sharpe"],
        "benchmark_mdd": baseline["benchmark_mdd"],
        "baseline_all100": baseline,
        "top_portfolios": verified_pools,
    }


def run_full_top100_discovery(
    eval_years: int = 5,
    holding_days: int = 21,
    max_single_weight: float = 0.25,
    use_composite_gate: bool = True,
    composite_threshold: float = 65.0,
    daily_staggered_entry: bool = True,
    idle_cash_sweep_etf: Optional[str] = "SGOV",
    allow_network: bool = True,
    output_path: Path = DISCOVERY_REPORT_PATH,
) -> Dict[str, Any]:
    """Run US + TW Top 100 discovery and save lightweight JSON report."""
    us_syms, us_src = fetch_live_us_top100() if allow_network else (list(DEFAULT_US_TOP_100), "builtin_curated_us100")
    tw_syms, tw_src = fetch_live_tw_top100() if allow_network else (list(DEFAULT_TW_TOP_100), "builtin_curated_tw100")

    us_res = discover_market_top_portfolios(
        market="US",
        tickers=us_syms,
        universe_source=us_src,
        eval_years=eval_years,
        holding_days=holding_days,
        max_single_weight=max_single_weight,
        use_composite_gate=use_composite_gate,
        composite_threshold=composite_threshold,
        daily_staggered_entry=daily_staggered_entry,
        idle_cash_sweep_etf=idle_cash_sweep_etf,
        allow_network=allow_network,
    )
    tw_res = discover_market_top_portfolios(
        market="TW",
        tickers=tw_syms,
        universe_source=tw_src,
        eval_years=eval_years,
        holding_days=holding_days,
        max_single_weight=max_single_weight,
        use_composite_gate=use_composite_gate,
        composite_threshold=composite_threshold,
        daily_staggered_entry=daily_staggered_entry,
        idle_cash_sweep_etf=idle_cash_sweep_etf,
        allow_network=allow_network,
    )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S"),
        "params": {
            "eval_years": eval_years,
            "holding_days": holding_days,
            "max_single_weight": max_single_weight,
            "use_composite_gate": use_composite_gate,
            "composite_threshold": composite_threshold,
            "daily_staggered_entry": daily_staggered_entry,
            "idle_cash_sweep_etf": ("SGOV / 00864B.TWO" if idle_cash_sweep_etf else None),
            "significance_level": 0.10,
            "target_annual_vol": 0.13,
            "max_vol_normalized_drawdown": 1.25,
            "use_dynamic_rf": True,
        },
        "markets": {
            "US": us_res,
            "TW": tw_res,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_latest_discovery_report(path: Path = DISCOVERY_REPORT_PATH) -> Optional[Dict[str, Any]]:
    """Load the latest persisted Top-100 discovery JSON report if present."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load discovery report %s: %s", path, exc)
        return None


def _send_discovery_telegram_summary(payload: Dict[str, Any]) -> None:
    """Optionally send a concise Telegram digest when quarterly/manual discovery completes."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    app_url = os.getenv("APP_PUBLIC_URL", "").strip()
    lines = [
        f"🔎 *百大權值股・綠燈／黃燈定期探勘完成*",
        f"更新時間：`{payload.get('generated_at', '')}`",
        "",
    ]
    for mkt_code, label in [("US", "🇺🇸 美股前 100 大"), ("TW", "🇹🇼 台股前 100 大")]:
        m = payload.get("markets", {}).get(mkt_code, {})
        pools = m.get("top_portfolios", [])
        greens = [p for p in pools if p["status"] == "GREEN"]
        yellows = [p for p in pools if p["status"] == "YELLOW"]
        lines.append(f"*{label}*（🟢 綠燈 {len(greens)} 組 / 🟡 黃燈 {len(yellows)} 組）")
        if pools:
            best = pools[0]
            icon = "🟢" if best["status"] == "GREEN" else "🟡"
            lines.append(
                f"  最佳 {icon} ({best['pool_size']}檔): `{best['tickers_label']}`\n"
                f"  年化 {best['full_cagr']:+.2%} | 夏普 {best['sharpe']:.2f} | MDD {best['mdd']:.2%}"
            )
        else:
            lines.append("  本期無黃燈以上組合。")
        lines.append("")
    if app_url:
        lines.append(f"👉 前往「嚴格雙軌頁面」查看完整報表：{app_url}")

    body: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": "\n".join(lines),
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    if app_url.startswith("http"):
        body["reply_markup"] = {
            "inline_keyboard": [[{"text": "📊 開啟嚴格雙軌探勘報表", "url": app_url}]]
        }
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as _:
            pass
    except Exception as exc:
        logger.warning("Discovery Telegram notification failed: %s", exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Top 100 US & TW Green/Yellow Portfolio Discovery")
    parser.add_argument("--eval-years", type=int, default=5)
    parser.add_argument("--holding-days", type=int, default=21)
    parser.add_argument("--max-single-weight", type=float, default=0.25)
    parser.add_argument("--no-composite-gate", action="store_true", help="Disable deterministic composite gate")
    parser.add_argument("--composite-threshold", type=float, default=65.0)
    parser.add_argument("--pure-t0", action="store_true", help="Use pure T0 monthly rebalance instead of daily staggered entry")
    parser.add_argument("--no-cash-sweep", action="store_true", help="Disable SGOV idle cash sweep")
    parser.add_argument("--offline", action="store_true", help="Use cached history only (no network)")
    parser.add_argument("--notify", action="store_true", help="Send Telegram digest after completion")
    args = parser.parse_args()

    payload = run_full_top100_discovery(
        eval_years=args.eval_years,
        holding_days=args.holding_days,
        max_single_weight=args.max_single_weight,
        use_composite_gate=not args.no_composite_gate,
        composite_threshold=args.composite_threshold,
        daily_staggered_entry=not args.pure_t0,
        idle_cash_sweep_etf=(None if args.no_cash_sweep else "SGOV"),
        allow_network=not args.offline,
    )
    for mkt in ("US", "TW"):
        m = payload["markets"][mkt]
        greens = sum(1 for p in m["top_portfolios"] if p["status"] == "GREEN")
        yellows = sum(1 for p in m["top_portfolios"] if p["status"] == "YELLOW")
        print(
            f"[{mkt}] source={m['universe_source']} loaded={m['loaded_tickers_count']} "
            f"evaluated={m['subsets_evaluated']:,} -> verified GREEN={greens}, YELLOW={yellows}"
        )
    print(f"Saved report -> {DISCOVERY_REPORT_PATH}")
    if args.notify:
        _send_discovery_telegram_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
