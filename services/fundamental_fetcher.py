"""Zero-lookahead Point-in-Time Fundamentals, Valuation, and Anti-Chasing Fetcher.

Multi-tier data source strategy (100% general across industries):
  1. US Stocks: Official SEC EDGAR Company Facts XBRL API (cached locally in .cache/market_data/sec_edgar/)
     with generalized XBRL tag priority tables and YTD-to-standalone-quarter decomposition.
     Every XBRL fact is strictly filtered by actual SEC `filed <= eval_date` (zero lookahead).
  2. Fallback / Supplement (TW stocks, ETFs, EPS surprise, insider transactions):
     yfinance statements strictly filtered by `quarter_end + 45d <= eval_date` (or exact
     announcement/transaction date <= eval_date).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from config import settings
from models.schemas import MarketType, PointInTimeFundamentals, PricePoint

logger = logging.getLogger(__name__)

# Conservative SEC / TWSE filing buffer when exact earnings release date is unavailable
DEFAULT_FILING_LAG_DAYS = 45
INSIDER_LOOKBACK_DAYS = 90
MA200_WINDOW = 200

SEC_USER_AGENT = "SubmartingaleScreener/1.0 (quant-research@submartingale.local)"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_CACHE_TTL_DAYS = 7

# Generalized XBRL us-gaap tag priority tables across industries (Tech, Healthcare, Retail, Industrial)
REVENUE_XBRL_TAGS: Tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "OperatingRevenues",
    "SalesRevenueServicesNet",
)

OPERATING_CF_XBRL_TAGS: Tuple[str, ...] = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)

CAPEX_XBRL_TAGS: Tuple[str, ...] = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsForCapitalImprovements",
    "CapitalExpendituresIncurredButNotYetPaid",
)

DILUTED_EPS_XBRL_TAGS: Tuple[str, ...] = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasic",
)

VALID_SEC_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}


def _to_date(val: Any) -> Optional[date]:
    """Safely convert Timestamp, datetime, date, or ISO string to a naive date."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 10 and s[4] == "-" and s[7] == "-":
            try:
                return date.fromisoformat(s[:10])
            except ValueError:
                pass
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, float) and np.isnan(val):
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.date()
    try:
        ts = pd.to_datetime(val, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.date()
    except Exception:
        return None


def _get_sec_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    base = cache_dir or settings.CACHE_DIR
    sec_dir = base / "sec_edgar"
    sec_dir.mkdir(parents=True, exist_ok=True)
    return sec_dir


def _is_cache_fresh(path: Path, ttl_days: int = SEC_CACHE_TTL_DAYS) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds <= ttl_days * 86400


def _load_sec_ticker_to_cik_map(cache_dir: Optional[Path] = None) -> Dict[str, str]:
    """Load SEC ticker -> 10-digit zero-padded CIK mapping with local disk cache."""
    sec_dir = _get_sec_cache_dir(cache_dir)
    map_path = sec_dir / "company_tickers.json"
    raw_data: Optional[Dict[str, Any]] = None

    if _is_cache_fresh(map_path, ttl_days=SEC_CACHE_TTL_DAYS):
        try:
            raw_data = json.loads(map_path.read_text(encoding="utf-8"))
        except Exception:
            raw_data = None

    if raw_data is None:
        try:
            resp = httpx.get(
                SEC_TICKERS_URL,
                headers={"User-Agent": SEC_USER_AGENT},
                timeout=15.0,
            )
            resp.raise_for_status()
            raw_data = resp.json()
            map_path.write_text(json.dumps(raw_data), encoding="utf-8")
        except Exception as exc:
            logger.debug("Unable to fetch SEC company_tickers.json: %s", exc)
            if map_path.exists():
                try:
                    raw_data = json.loads(map_path.read_text(encoding="utf-8"))
                except Exception:
                    return {}
            else:
                return {}

    mapping: Dict[str, str] = {}
    if isinstance(raw_data, dict):
        for entry in raw_data.values():
            if not isinstance(entry, dict):
                continue
            sym = str(entry.get("ticker", "")).strip().upper()
            cik = entry.get("cik_str")
            if sym and cik is not None:
                try:
                    mapping[sym] = f"{int(cik):010d}"
                except (TypeError, ValueError):
                    continue
    return mapping


def _fetch_sec_company_facts(
    ticker: str,
    cache_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch and locally cache SEC EDGAR Company Facts JSON for a US ticker."""
    std_ticker = ticker.strip().upper().replace(".", "-")
    ticker_map = _load_sec_ticker_to_cik_map(cache_dir=cache_dir)
    cik = ticker_map.get(std_ticker) or ticker_map.get(ticker.strip().upper())
    if not cik:
        return None

    sec_dir = _get_sec_cache_dir(cache_dir)
    facts_path = sec_dir / f"CIK{cik}.json"
    if _is_cache_fresh(facts_path, ttl_days=SEC_CACHE_TTL_DAYS):
        try:
            return json.loads(facts_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    try:
        resp = httpx.get(
            SEC_COMPANY_FACTS_URL.format(cik=cik),
            headers={"User-Agent": SEC_USER_AGENT},
            timeout=20.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        facts_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload
    except Exception as exc:
        logger.debug("SEC Company Facts fetch failed for %s (CIK %s): %s", ticker, cik, exc)
        if facts_path.exists():
            try:
                return json.loads(facts_path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None


def extract_sec_quarterly_series(
    company_facts: Dict[str, Any],
    tag_priority: Sequence[str],
    t0_date: date,
    preferred_units: Sequence[str] = ("USD",),
    split_events: Sequence[Tuple[str, float]] = (),
) -> List[Tuple[date, float, date]]:
    """Extract standalone quarterly (period_end, value, filed_date) tuples strictly with filed_date <= t0_date.

    Handles:
      - Multi-tag XBRL priority fallback across industries and historical taxonomy transitions.
      - Strict zero-lookahead invariant: every raw and derived fact satisfies `filed_date <= t0_date`.
      - Per-fact split / reverse-split normalization BEFORE YTD-to-standalone subtraction when
        `split_events` is provided for per-share metrics (`USD/shares`).
      - Standalone quarters (75..105 days) AND YTD-to-standalone decomposition (Q2=6M-3M, Q3=9M-6M, Q4=FY-9M).
    Returns list sorted descending by period_end (most recent quarter first).
    """
    us_gaap = (company_facts or {}).get("facts", {}).get("us-gaap", {})
    if not isinstance(us_gaap, dict) or not us_gaap:
        return []

    is_per_share = bool(split_events) and any("shares" in u.lower() for u in preferred_units)

    def _split_factor_for_filed(f_dt: date) -> float:
        factor = 1.0
        f_iso = f_dt.isoformat()
        for sp_date, sp_ratio in split_events:
            if f_iso < sp_date and sp_ratio > 0:
                factor *= sp_ratio
        return factor

    # Map quarter_end -> (val, filed_date) merged across tags in priority order
    resolved_quarters: Dict[date, Tuple[float, date]] = {}

    for tag in tag_priority:
        tag_obj = us_gaap.get(tag)
        if not isinstance(tag_obj, dict):
            continue
        units_dict = tag_obj.get("units", {})
        if not isinstance(units_dict, dict):
            continue

        raw_entries: List[Dict[str, Any]] = []
        for unit_key in preferred_units:
            if unit_key in units_dict and isinstance(units_dict[unit_key], list):
                raw_entries = units_dict[unit_key]
                break
        if not raw_entries:
            # Fallback to first available unit key if preferred not found
            for unit_entries in units_dict.values():
                if isinstance(unit_entries, list) and unit_entries:
                    raw_entries = unit_entries
                    break
        if not raw_entries:
            continue

        # Step 1: Strictly filter by filed_date <= t0_date and valid 10-Q/10-K forms
        # Deduplicate by (start, end), keeping the latest amendment filed <= t0_date
        period_facts: Dict[Tuple[date, date], Tuple[float, date]] = {}
        for entry in raw_entries:
            form = str(entry.get("form", "")).strip().upper()
            if form and form not in VALID_SEC_FORMS:
                continue
            filed_dt = _to_date(entry.get("filed"))
            start_dt = _to_date(entry.get("start"))
            end_dt = _to_date(entry.get("end"))
            if filed_dt is None or start_dt is None or end_dt is None:
                continue
            # HARD ZERO-LOOKAHEAD INVARIANT
            if filed_dt > t0_date or end_dt > t0_date:
                continue
            raw_val = entry.get("val")
            if raw_val is None:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(val):
                continue
            if is_per_share:
                val = val / _split_factor_for_filed(filed_dt)

            key = (start_dt, end_dt)
            prev = period_facts.get(key)
            if prev is None or filed_dt >= prev[1]:
                period_facts[key] = (val, filed_dt)

        if not period_facts:
            continue

        # Step 2: Collect direct standalone quarters (75..105 days covers 12/13-week & calendar quarters)
        tag_quarters: Dict[date, Tuple[float, date]] = {}
        by_start: Dict[date, List[Tuple[date, float, date]]] = {}
        for (start_dt, end_dt), (val, filed_dt) in period_facts.items():
            duration = (end_dt - start_dt).days
            by_start.setdefault(start_dt, []).append((end_dt, val, filed_dt))
            if 75 <= duration <= 105:
                existing = tag_quarters.get(end_dt)
                if existing is None or filed_dt >= existing[1]:
                    tag_quarters[end_dt] = (val, filed_dt)

        # Step 3: Derive standalone quarters from YTD/Annual cumulative facts sharing the same fiscal start
        # (e.g. Q2 = 6M - 3M, Q3 = 9M - 6M, Q4 = 12M - 9M)
        for start_dt, spans in by_start.items():
            spans.sort(key=lambda item: item[0])
            for i in range(1, len(spans)):
                curr_end, curr_val, curr_filed = spans[i]
                if curr_end in tag_quarters:
                    continue
                # Find the immediately preceding cumulative span ~1 quarter (75..105d) earlier
                for j in range(i - 1, -1, -1):
                    prev_end, prev_val, prev_filed = spans[j]
                    gap_days = (curr_end - prev_end).days
                    if 75 <= gap_days <= 105:
                        derived_val = curr_val - prev_val
                        derived_filed = max(curr_filed, prev_filed)
                        if derived_filed <= t0_date:
                            tag_quarters[curr_end] = (derived_val, derived_filed)
                        break

        # Merge into resolved_quarters without overwriting higher-priority tag dates
        # (Use 10-day proximity tolerance to avoid duplicating same fiscal quarter across tags)
        for q_end, (val, filed_dt) in tag_quarters.items():
            is_near_existing = any(abs((q_end - ex_dt).days) <= 10 for ex_dt in resolved_quarters)
            if not is_near_existing:
                resolved_quarters[q_end] = (val, filed_dt)

    result = [(q_end, val, filed_dt) for q_end, (val, filed_dt) in resolved_quarters.items()]
    result.sort(key=lambda triple: triple[0], reverse=True)
    return result


def _extract_row_series(
    df: Optional[pd.DataFrame],
    candidate_labels: Sequence[str],
    t0_date: date,
    filing_lag_days: int = DEFAULT_FILING_LAG_DAYS,
    announcement_dates: Optional[Dict[date, date]] = None,
) -> List[Tuple[date, float]]:
    """Extract (quarter_end_date, value) pairs strictly available on or before t0_date from yfinance."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []

    lower_index = {str(idx).strip().lower(): idx for idx in df.index}
    matched_idx = None
    for label in candidate_labels:
        key = label.strip().lower()
        if key in lower_index:
            matched_idx = lower_index[key]
            break
    if matched_idx is None:
        return []

    row = df.loc[matched_idx]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    cutoff_q_end = t0_date - timedelta(days=filing_lag_days)
    pairs: List[Tuple[date, float]] = []
    for col, raw_val in row.items():
        q_end = _to_date(col)
        if q_end is None:
            continue
        if announcement_dates and q_end in announcement_dates:
            if announcement_dates[q_end] > t0_date:
                continue
        else:
            if q_end > cutoff_q_end:
                continue
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(num):
            pairs.append((q_end, num))

    pairs.sort(key=lambda pair: pair[0], reverse=True)
    return pairs


def _normalize_prices_df(
    prices_df: Optional[Union[pd.DataFrame, Sequence[PricePoint]]],
    t0_date: date,
) -> pd.DataFrame:
    """Return a clean ascending DataFrame(date, close) strictly filtered to date <= t0_date."""
    if prices_df is None:
        return pd.DataFrame(columns=["date", "close"])

    if isinstance(prices_df, pd.DataFrame):
        if prices_df.empty:
            return pd.DataFrame(columns=["date", "close"])
        df = prices_df.copy()
        if "date" in df.columns:
            df = df.assign(_dt=df["date"].apply(_to_date))
        else:
            df = df.assign(_dt=pd.Series([_to_date(idx) for idx in df.index], index=df.index))

        close_col = None
        for col in ("close", "Close", "Adj Close", "adj_close"):
            if col in df.columns:
                close_col = col
                break
        if close_col is None:
            return pd.DataFrame(columns=["date", "close"])

        clean = pd.DataFrame({"date": df["_dt"], "close": pd.to_numeric(df[close_col], errors="coerce")})
    else:
        rows = [{"date": _to_date(p.date), "close": float(p.close)} for p in prices_df]
        clean = pd.DataFrame(rows)

    clean = clean.dropna(subset=["date", "close"])
    clean = clean[clean["date"] <= t0_date]
    clean = clean[clean["close"] > 0.0]
    clean = clean.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return clean


def _compute_earnings_surprise_at_t0(
    ticker_obj: Any,
    t0_date: date,
) -> Optional[float]:
    """Extract the most recent EPS surprise (%) strictly announced on or before t0_date."""
    for attr in ("earnings_dates", "earnings_history"):
        try:
            raw_df = getattr(ticker_obj, attr, None)
        except Exception:
            raw_df = None
        if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            continue

        candidates: List[Tuple[date, float]] = []
        for idx, row in raw_df.iterrows():
            ann_date = _to_date(idx)
            if ann_date is None:
                for col in ("Earnings Date", "Date", "date", "quarter"):
                    if col in raw_df.columns:
                        ann_date = _to_date(row[col])
                        if ann_date is not None:
                            break
            if ann_date is None or ann_date > t0_date:
                continue

            surprise_val: Optional[float] = None
            for col in ("Surprise(%)", "surprisePercent", "surprise_pct"):
                if col in raw_df.columns and pd.notna(row[col]):
                    try:
                        val = float(row[col])
                        if np.isfinite(val):
                            if col == "surprisePercent" and abs(val) <= 2.0:
                                val *= 100.0
                            surprise_val = round(val, 2)
                            break
                    except (TypeError, ValueError):
                        pass

            if surprise_val is None:
                est_val = None
                rep_val = None
                for col in ("EPS Estimate", "epsEstimate"):
                    if col in raw_df.columns and pd.notna(row[col]):
                        try:
                            est_val = float(row[col])
                            break
                        except (TypeError, ValueError):
                            pass
                for col in ("Reported EPS", "epsActual"):
                    if col in raw_df.columns and pd.notna(row[col]):
                        try:
                            rep_val = float(row[col])
                            break
                        except (TypeError, ValueError):
                            pass
                if (
                    est_val is not None
                    and rep_val is not None
                    and np.isfinite(est_val)
                    and np.isfinite(rep_val)
                    and abs(est_val) > 1e-9
                ):
                    surprise_val = round(((rep_val - est_val) / abs(est_val)) * 100.0, 2)

            if surprise_val is not None:
                candidates.append((ann_date, surprise_val))

        if candidates:
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            return candidates[0][1]

    return None


def _compute_insider_net_sell_flag(
    ticker_obj: Any,
    t0_date: date,
    lookback_days: int = INSIDER_LOOKBACK_DAYS,
) -> Optional[bool]:
    """Detect significant net insider selling strictly within [t0_date - 90d, t0_date]."""
    try:
        df = getattr(ticker_obj, "insider_transactions", None)
    except Exception:
        df = None
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None

    window_start = t0_date - timedelta(days=lookback_days)
    sell_shares = 0.0
    buy_shares = 0.0
    sell_count = 0
    buy_count = 0
    valid_rows = 0

    for _, row in df.iterrows():
        tx_date = None
        for col in ("Start Date", "Date", "Transaction Date", "date"):
            if col in df.columns:
                tx_date = _to_date(row[col])
                if tx_date is not None:
                    break
        if tx_date is None or tx_date > t0_date or tx_date < window_start:
            continue

        text_blob = " ".join(
            str(row[c]).lower()
            for c in ("Text", "Transaction", "Ownership")
            if c in df.columns and pd.notna(row[c])
        )
        shares = 0.0
        if "Shares" in df.columns and pd.notna(row["Shares"]):
            try:
                shares = abs(float(row["Shares"]))
            except (TypeError, ValueError):
                shares = 0.0

        if "sale" in text_blob or "sell" in text_blob:
            sell_shares += shares
            sell_count += 1
            valid_rows += 1
        elif "purchase" in text_blob or "buy" in text_blob:
            buy_shares += shares
            buy_count += 1
            valid_rows += 1

    if valid_rows == 0:
        return False

    if sell_shares > buy_shares and (sell_shares >= 2.0 * max(buy_shares, 1.0) or (sell_count >= 2 and buy_count == 0)):
        return True
    return False


def _pair_sec_fcf_series(
    ocf_triples: List[Tuple[date, float, date]],
    capex_triples: List[Tuple[date, float, date]],
) -> List[Tuple[date, float, date]]:
    """Compute quarterly FCF = OCF - abs(CapEx) by matching fiscal quarter-end dates within 10 days."""
    fcf_triples: List[Tuple[date, float, date]] = []
    for ocf_dt, ocf_val, ocf_filed in ocf_triples:
        matched_capex: Optional[Tuple[date, float, date]] = None
        for cx_dt, cx_val, cx_filed in capex_triples:
            if abs((ocf_dt - cx_dt).days) <= 10:
                matched_capex = (cx_dt, cx_val, cx_filed)
                break
        if matched_capex is not None:
            fcf_val = ocf_val - abs(matched_capex[1])
            fcf_triples.append((ocf_dt, fcf_val, max(ocf_filed, matched_capex[2])))
    fcf_triples.sort(key=lambda triple: triple[0], reverse=True)
    return fcf_triples


def fetch_point_in_time_fundamentals(
    ticker: str,
    market: MarketType,
    eval_date: Union[str, date],
    prices_df: Optional[Union[pd.DataFrame, Sequence[PricePoint]]] = None,
    ticker_obj: Any = None,
    sec_company_facts: Optional[Dict[str, Any]] = None,
    use_sec_edgar: bool = True,
    cache_dir: Optional[Path] = None,
    filing_lag_days: int = DEFAULT_FILING_LAG_DAYS,
) -> PointInTimeFundamentals:
    """Fetch strictly point-in-time (<= eval_date) fundamentals, valuation, and anti-chasing metrics.

    Multi-tier strategy:
      - US stocks: Priority 1 = SEC EDGAR Company Facts XBRL API (exact `filed <= eval_date`),
        Priority 2 = yfinance quarterly statements (`quarter_end + 45d <= eval_date`).
      - TW stocks / ETFs: yfinance quarterly statements with graceful None degradation.
    """
    t0_date = date.fromisoformat(eval_date) if isinstance(eval_date, str) else eval_date
    clean_prices = _normalize_prices_df(prices_df, t0_date=t0_date)

    # Pillar 4a: 200-day MA extension (strictly from <= T0 closes)
    ma200_extension_pct: Optional[float] = None
    close_t0: Optional[float] = None
    if not clean_prices.empty:
        close_t0 = float(clean_prices["close"].iloc[-1])
        if len(clean_prices) >= MA200_WINDOW:
            ma200 = float(clean_prices["close"].iloc[-MA200_WINDOW:].mean())
            if ma200 > 0.0:
                ma200_extension_pct = round((close_t0 - ma200) / ma200, 4)

    # --- Tier 1 Source (US): SEC EDGAR Company Facts XBRL (exact filed_date <= t0_date) ---
    rev_dated: List[Tuple[date, float, date]] = []
    fcf_dated: List[Tuple[date, float, date]] = []
    eps_dated: List[Tuple[date, float, date]] = []

    if market == "US" and (sec_company_facts is not None or (use_sec_edgar and ticker_obj is None)):
        facts_json = sec_company_facts
        if facts_json is None:
            facts_json = _fetch_sec_company_facts(ticker=ticker, cache_dir=cache_dir)
        if facts_json:
            rev_dated = extract_sec_quarterly_series(
                facts_json, REVENUE_XBRL_TAGS, t0_date=t0_date, preferred_units=("USD",)
            )
            ocf_dated = extract_sec_quarterly_series(
                facts_json, OPERATING_CF_XBRL_TAGS, t0_date=t0_date, preferred_units=("USD",)
            )
            capex_dated = extract_sec_quarterly_series(
                facts_json, CAPEX_XBRL_TAGS, t0_date=t0_date, preferred_units=("USD",)
            )
            fcf_dated = _pair_sec_fcf_series(ocf_dated, capex_dated)
            eps_dated = extract_sec_quarterly_series(
                facts_json, DILUTED_EPS_XBRL_TAGS, t0_date=t0_date, preferred_units=("USD/shares",)
            )

    # --- Tier 2 Source (Fallback / Supplement): yfinance ---
    yf_obj = ticker_obj
    if yf_obj is None and sec_company_facts is None:
        try:
            yf_obj = yf.Ticker(ticker)
        except Exception as exc:
            logger.warning("Failed to initialize yfinance Ticker for %s: %s", ticker, exc)
            yf_obj = None

    q_income = None
    q_cashflow = None
    q_balance = None
    if yf_obj is not None:
        try:
            q_income = getattr(yf_obj, "quarterly_income_stmt", None)
        except Exception:
            q_income = None
        if len(fcf_dated) < 4:
            try:
                q_cashflow = getattr(yf_obj, "quarterly_cashflow", None)
            except Exception:
                q_cashflow = None
        try:
            q_balance = getattr(yf_obj, "quarterly_balance_sheet", None)
        except Exception:
            q_balance = None

    rev_series: List[Tuple[date, float]] = [(d, v) for d, v, _ in rev_dated]
    if len(rev_series) < 5 and q_income is not None:
        yf_rev = _extract_row_series(
            q_income,
            candidate_labels=("Total Revenue", "Operating Revenue", "Revenue"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if len(yf_rev) > len(rev_series):
            rev_series = yf_rev

    fcf_series: List[Tuple[date, float]] = [(d, v) for d, v, _ in fcf_dated]
    if len(fcf_series) < 4 and q_cashflow is not None:
        yf_fcf = _extract_row_series(
            q_cashflow,
            candidate_labels=("Free Cash Flow",),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if not yf_fcf:
            ocf_series = _extract_row_series(
                q_cashflow,
                candidate_labels=("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
                t0_date=t0_date,
                filing_lag_days=filing_lag_days,
            )
            capex_series = _extract_row_series(
                q_cashflow,
                candidate_labels=("Capital Expenditure", "Capital Expenditures"),
                t0_date=t0_date,
                filing_lag_days=filing_lag_days,
            )
            capex_by_date = dict(capex_series)
            yf_fcf = [(dt, ocf + capex_by_date[dt]) for dt, ocf in ocf_series if dt in capex_by_date]
        if len(yf_fcf) > len(fcf_series):
            fcf_series = yf_fcf

    eps_series: List[Tuple[date, float, date]] = list(eps_dated)
    if len(eps_series) < 4 and q_income is not None:
        yf_eps = _extract_row_series(
            q_income,
            candidate_labels=("Diluted EPS", "Basic EPS"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if len(yf_eps) > len(eps_series):
            eps_series = [(dt, val, dt + timedelta(days=filing_lag_days)) for dt, val in yf_eps]

    # --- Pillar 1: Fundamental Cash Generation Quality ---
    latest_revenue_yoy: Optional[float] = None
    revenue_acceleration: Optional[float] = None
    if len(rev_series) >= 5 and abs(rev_series[4][1]) > 1e-9:
        latest_revenue_yoy = round((rev_series[0][1] - rev_series[4][1]) / abs(rev_series[4][1]), 4)
        if len(rev_series) >= 6 and abs(rev_series[5][1]) > 1e-9:
            prev_yoy = (rev_series[1][1] - rev_series[5][1]) / abs(rev_series[5][1])
            revenue_acceleration = round(latest_revenue_yoy - prev_yoy, 4)

    free_cash_flow_ttm: Optional[float] = None
    fcf_margin: Optional[float] = None
    fcf_is_positive_and_growing: Optional[bool] = None
    if len(fcf_series) >= 4:
        free_cash_flow_ttm = round(float(sum(v for _, v in fcf_series[:4])), 2)
        if len(rev_series) >= 4:
            rev_ttm = float(sum(v for _, v in rev_series[:4]))
            if rev_ttm > 0.0:
                fcf_margin = round(free_cash_flow_ttm / rev_ttm, 4)
        if len(fcf_series) >= 8:
            prev_fcf_ttm = float(sum(v for _, v in fcf_series[4:8]))
            fcf_is_positive_and_growing = bool(free_cash_flow_ttm > 0.0 and free_cash_flow_ttm > prev_fcf_ttm)
        elif len(fcf_series) >= 5:
            fcf_is_positive_and_growing = bool(free_cash_flow_ttm > 0.0 and fcf_series[0][1] > fcf_series[4][1])
        else:
            fcf_is_positive_and_growing = bool(free_cash_flow_ttm > 0.0)

    # --- Pillar 1b: Profitability Margins, ROE & Balance-Sheet Solvency (StockSimplifier-inspired PIT) ---
    gross_margin: Optional[float] = None
    gross_margin_yoy_change: Optional[float] = None
    operating_margin: Optional[float] = None
    roe_ttm: Optional[float] = None
    debt_to_equity: Optional[float] = None
    interest_coverage: Optional[float] = None

    if q_income is not None:
        yf_rev_for_margin = _extract_row_series(
            q_income,
            candidate_labels=("Total Revenue", "Operating Revenue", "Revenue"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        rev_by_dt = dict(yf_rev_for_margin)

        gp_series = _extract_row_series(
            q_income,
            candidate_labels=("Gross Profit",),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if gp_series:
            latest_dt, latest_gp = gp_series[0]
            latest_rev = rev_by_dt.get(latest_dt, 0.0)
            if latest_rev > 0.0:
                gross_margin = round(latest_gp / latest_rev, 4)
                if len(gp_series) >= 5:
                    yoy_dt, yoy_gp = gp_series[4]
                    yoy_rev = rev_by_dt.get(yoy_dt, 0.0)
                    if yoy_rev > 0.0:
                        gross_margin_yoy_change = round(gross_margin - (yoy_gp / yoy_rev), 4)

        ebit_series = _extract_row_series(
            q_income,
            candidate_labels=("Operating Income", "EBIT", "Total Operating Income As Reported"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if ebit_series:
            ebit_dt, latest_ebit = ebit_series[0]
            ebit_rev = rev_by_dt.get(ebit_dt, 0.0)
            if ebit_rev > 0.0:
                operating_margin = round(latest_ebit / ebit_rev, 4)

            int_series = _extract_row_series(
                q_income,
                candidate_labels=("Interest Expense", "Interest Expense Non Operating"),
                t0_date=t0_date,
                filing_lag_days=filing_lag_days,
            )
            if len(ebit_series) >= 4 and len(int_series) >= 4:
                ebit_ttm = float(sum(v for _, v in ebit_series[:4]))
                int_ttm = abs(float(sum(v for _, v in int_series[:4])))
                if int_ttm > 1e-6:
                    interest_coverage = round(ebit_ttm / int_ttm, 2)

        net_inc_series = _extract_row_series(
            q_income,
            candidate_labels=("Net Income", "Net Income Common Stockholders"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
    else:
        net_inc_series = []

    if q_balance is not None:
        equity_series = _extract_row_series(
            q_balance,
            candidate_labels=("Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        debt_series = _extract_row_series(
            q_balance,
            candidate_labels=("Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"),
            t0_date=t0_date,
            filing_lag_days=filing_lag_days,
        )
        if equity_series and equity_series[0][1] > 0.0:
            latest_equity = equity_series[0][1]
            if len(net_inc_series) >= 4:
                ni_ttm = float(sum(v for _, v in net_inc_series[:4]))
                roe_ttm = round(ni_ttm / latest_equity, 4)
            if debt_series and debt_series[0][1] >= 0.0:
                debt_to_equity = round(debt_series[0][1] / latest_equity, 2)

    # --- Pillar 2: Forward Expectation Gap (EPS Surprise) ---
    earnings_surprise_pct = _compute_earnings_surprise_at_t0(yf_obj, t0_date=t0_date) if yf_obj is not None else None

    # --- Pillar 3: Valuation Safety Margin (TTM P/E & 1Y Historical Percentile) ---
    # Strictly zero-lookahead: never backfill earlier dates with future ttm_eps_t0.
    # Also adjust as-reported SEC EPS by post-filing cumulative stock splits when available,
    # preventing 10x P/E distortion when dividing split-adjusted close by pre-split SEC EPS.
    split_events: List[Tuple[date, float]] = []
    if yf_obj is not None:
        try:
            splits_series = getattr(yf_obj, "splits", None)
            if isinstance(splits_series, pd.Series) and not splits_series.empty:
                for sp_idx, sp_ratio in splits_series.items():
                    sp_dt = _to_date(sp_idx)
                    try:
                        ratio_f = float(sp_ratio)
                    except (TypeError, ValueError):
                        continue
                    if sp_dt is not None and np.isfinite(ratio_f) and ratio_f > 0.0 and not np.isclose(ratio_f, 1.0):
                        split_events.append((sp_dt, ratio_f))
        except Exception:
            split_events = []

    def _split_adjust_eps(raw_eps: float, q_end_dt: date) -> float:
        """Adjust historical as-reported EPS for stock splits occurring strictly after q_end_dt."""
        if not split_events:
            return raw_eps
        cum_factor = 1.0
        for sp_dt, ratio in split_events:
            if sp_dt > q_end_dt:
                cum_factor *= ratio
        return raw_eps / cum_factor if cum_factor > 0.0 else raw_eps

    adj_eps_series: List[Tuple[date, float, date]] = [
        (q_dt, _split_adjust_eps(val, q_dt), filed_dt) for q_dt, val, filed_dt in eps_series
    ]

    ttm_pe_at_t0: Optional[float] = None
    pe_1y_percentile: Optional[float] = None
    if close_t0 is not None and len(adj_eps_series) >= 4:
        ttm_eps_t0 = float(sum(v for _, v, _ in adj_eps_series[:4]))
        if ttm_eps_t0 > 0.0:
            ttm_pe_at_t0 = round(close_t0 / ttm_eps_t0, 2)

            one_year_ago = t0_date - timedelta(days=365)
            recent_prices = clean_prices[clean_prices["date"] >= one_year_ago]
            pe_values: List[float] = []
            for _, prow in recent_prices.iterrows():
                p_dt: date = prow["date"]
                p_close = float(prow["close"])
                avail_eps = [v for _, v, filed_dt in adj_eps_series if filed_dt <= p_dt]
                # ZERO-LOOKAHEAD GUARD: skip dates lacking 4 filed quarters; NEVER leak ttm_eps_t0
                if len(avail_eps) < 4:
                    continue
                ttm_eps_d = float(sum(avail_eps[:4]))
                if ttm_eps_d > 0.0:
                    pe_values.append(p_close / ttm_eps_d)
            if len(pe_values) >= 20:
                arr = np.asarray(pe_values, dtype=float)
                pe_1y_percentile = round(float((arr <= ttm_pe_at_t0).mean() * 100.0), 1)

    # --- Pillar 4b: Insider Net Selling (90d lookback <= T0) ---
    insider_net_sell_90d_flag = (
        _compute_insider_net_sell_flag(yf_obj, t0_date=t0_date) if yf_obj is not None else None
    )

    return PointInTimeFundamentals(
        latest_revenue_yoy=latest_revenue_yoy,
        revenue_acceleration=revenue_acceleration,
        free_cash_flow_ttm=free_cash_flow_ttm,
        fcf_margin=fcf_margin,
        fcf_is_positive_and_growing=fcf_is_positive_and_growing,
        gross_margin=gross_margin,
        gross_margin_yoy_change=gross_margin_yoy_change,
        operating_margin=operating_margin,
        roe_ttm=roe_ttm,
        debt_to_equity=debt_to_equity,
        interest_coverage=interest_coverage,
        earnings_surprise_pct=earnings_surprise_pct,
        ttm_pe_at_t0=ttm_pe_at_t0,
        pe_1y_percentile=pe_1y_percentile,
        ma200_extension_pct=ma200_extension_pct,
        insider_net_sell_90d_flag=insider_net_sell_90d_flag,
    )


# ---------------------------------------------------------------------------
# Zero-Quota Deterministic Composite Score (No AI / No Tavily — Pillars 1, 3, 4)
# ---------------------------------------------------------------------------

# Proportional re-normalization of base 35:20:15 weights after removing Pillar 2 (news)
DEFAULT_PILLAR_134_WEIGHTS: Tuple[float, float, float] = (35.0 / 70.0, 20.0 / 70.0, 15.0 / 70.0)


@dataclass(frozen=True)
class DeterministicCompositeScore:
    """Zero-quota deterministic composite score combining Quant + Pillars 1, 3, 4 (no LLM)."""

    quant_score: float
    p1_fundamental: Optional[float]
    p3_valuation: Optional[float]
    p4_crowding: Optional[float]
    fundamental_score: Optional[float]
    composite_score: float
    passed_threshold: bool
    threshold: float


class PreloadedYFTicker:
    """In-memory snapshot of a yfinance Ticker's quarterly statements & splits (avoids N*D HTTP calls)."""

    def __init__(self, ticker: str, fetch: bool = True) -> None:
        self.ticker = ticker
        self.quarterly_income_stmt = None
        self.quarterly_cashflow = None
        self.quarterly_balance_sheet = None
        self.earnings_dates = None
        self.insider_transactions = None
        self.splits = None
        if not fetch:
            return
        try:
            obj = yf.Ticker(ticker)
            for attr in (
                "quarterly_income_stmt",
                "quarterly_cashflow",
                "quarterly_balance_sheet",
                "splits",
                "insider_transactions",
            ):
                try:
                    setattr(self, attr, getattr(obj, attr, None))
                except Exception:
                    setattr(self, attr, None)
        except Exception as exc:
            logger.debug("PreloadedYFTicker init failed for %s: %s", ticker, exc)


def preload_yf_ticker_data(ticker: str) -> PreloadedYFTicker:
    """Fetch yfinance quarterly statements & splits ONCE per ticker for fast multi-date backtests."""
    return PreloadedYFTicker(ticker)


def compute_deterministic_pillars_134(
    fundamentals: Optional[PointInTimeFundamentals],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute deterministic Pillar 1 (quality/red-flags), Pillar 3 (valuation), Pillar 4 (crowding)."""
    if fundamentals is None:
        return None, None, None

    p1: Optional[float] = None
    p3: Optional[float] = None
    p4: Optional[float] = None

    has_red_flag = (
        (fundamentals.gross_margin_yoy_change is not None and fundamentals.gross_margin_yoy_change <= -0.03)
        or (fundamentals.roe_ttm is not None and fundamentals.roe_ttm < 0.0)
        or (fundamentals.interest_coverage is not None and fundamentals.interest_coverage < 3.0)
        or (fundamentals.debt_to_equity is not None and fundamentals.debt_to_equity > 2.5)
    )
    if (
        fundamentals.latest_revenue_yoy is not None
        or fundamentals.fcf_is_positive_and_growing is not None
        or fundamentals.fcf_margin is not None
        or has_red_flag
    ):
        s1 = 60.0
        if fundamentals.latest_revenue_yoy is not None:
            s1 += float(np.clip(fundamentals.latest_revenue_yoy * 100.0, -25.0, 25.0))
        if fundamentals.revenue_acceleration is not None:
            s1 += 8.0 if fundamentals.revenue_acceleration > 0 else -5.0
        if fundamentals.fcf_is_positive_and_growing is True:
            s1 += 15.0
        elif fundamentals.fcf_is_positive_and_growing is False:
            s1 -= 20.0
        if fundamentals.gross_margin_yoy_change is not None and fundamentals.gross_margin_yoy_change <= -0.03:
            s1 -= 10.0
        if fundamentals.roe_ttm is not None and fundamentals.roe_ttm < 0.0:
            s1 -= 10.0
        if fundamentals.interest_coverage is not None and fundamentals.interest_coverage < 3.0:
            s1 -= 12.0
        if fundamentals.debt_to_equity is not None and fundamentals.debt_to_equity > 2.5:
            s1 -= 8.0
        p1 = round(float(np.clip(s1, 0.0, 100.0)), 1)

    if fundamentals.pe_1y_percentile is not None:
        if fundamentals.pe_1y_percentile > 90.0:
            p3 = 35.0
        elif fundamentals.pe_1y_percentile > 75.0:
            p3 = 60.0
        else:
            p3 = 82.0

    if fundamentals.ma200_extension_pct is not None or fundamentals.insider_net_sell_90d_flag is not None:
        s4 = 75.0
        if fundamentals.ma200_extension_pct is not None:
            if fundamentals.ma200_extension_pct > 0.35:
                s4 = 35.0
            elif 0.05 <= fundamentals.ma200_extension_pct <= 0.25:
                s4 = 85.0
            elif fundamentals.ma200_extension_pct < 0.0:
                s4 = 45.0
        if fundamentals.insider_net_sell_90d_flag is True:
            s4 -= 15.0
        p4 = round(float(np.clip(s4, 0.0, 100.0)), 1)

    return p1, p3, p4


def compute_deterministic_composite_score(
    quant_score: float,
    fundamentals: Optional[PointInTimeFundamentals],
    threshold: float = 65.0,
    quant_weight: float = 0.50,
    pillar_weights: Tuple[float, float, float] = DEFAULT_PILLAR_134_WEIGHTS,
) -> DeterministicCompositeScore:
    """Combine Quant score and deterministic Pillars 1/3/4 into a 0-quota Composite Score (綜合分數).

    - No LLM, no Tavily calls.
    - Dynamically re-normalizes across non-None pillars; if all 3 pillars are unavailable
      (e.g., ETFs or missing statements), falls back cleanly to `quant_score`.
    """
    p1, p3, p4 = compute_deterministic_pillars_134(fundamentals)
    # Guardrail: require at least one true fundamental pillar (P1 or P3) before blending.
    # Never let P4 (pure technical MA200 extension) expand from 21% to 100% when statements are missing
    # (e.g. TW historical cutoffs on yfinance), which would falsely kill strong trending stocks.
    if p1 is None and p3 is None:
        return DeterministicCompositeScore(
            quant_score=round(float(quant_score), 1),
            p1_fundamental=None,
            p3_valuation=None,
            p4_crowding=p4,
            fundamental_score=None,
            composite_score=round(float(quant_score), 1),
            passed_threshold=(round(float(quant_score), 1) >= float(threshold)),
            threshold=float(threshold),
        )

    w1, w3, w4 = pillar_weights
    parts: List[Tuple[float, float]] = []
    if p1 is not None and w1 > 0.0:
        parts.append((p1, w1))
    if p3 is not None and w3 > 0.0:
        parts.append((p3, w3))
    if p4 is not None and w4 > 0.0:
        parts.append((p4, w4))

    tot_w = sum(w for _, w in parts)
    if tot_w > 0.0:
        fund_score = round(sum(v * (w / tot_w) for v, w in parts), 1)
        comp_score = round(quant_weight * float(quant_score) + (1.0 - quant_weight) * fund_score, 1)
    else:
        fund_score = None
        comp_score = round(float(quant_score), 1)

    return DeterministicCompositeScore(
        quant_score=round(float(quant_score), 1),
        p1_fundamental=p1,
        p3_valuation=p3,
        p4_crowding=p4,
        fundamental_score=fund_score,
        composite_score=comp_score,
        passed_threshold=(comp_score >= float(threshold)),
        threshold=float(threshold),
    )
