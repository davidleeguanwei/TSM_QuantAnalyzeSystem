"""Dynamic Top-Universe Watchlist Synchronization (US Top-50 by Market Cap + TW Top-100).

Fetches live constituent lists and updates:
  - configs/us_top50_watchlist.txt  (Top 50 US mega-caps ranked by live market cap)
  - configs/tw_top100_watchlist.txt (Top 100 TWSE stocks via TWSE OpenAPI + Taiwan 50 core)
  - configs/daily_watchlist.txt     (Combined US Top-50 + TW Top-100 for 08:45 daily scan)

Gracefully falls back to curated market-cap-ordered lists in `engines/top100_discovery.py`
if any external data source is unreachable.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yfinance as yf

from config import BASE_DIR
from engines.top100_discovery import (
    DEFAULT_TW_TOP_100,
    DEFAULT_US_TOP_100,
    fetch_live_tw_top100,
    fetch_live_us_top100,
)

logger = logging.getLogger(__name__)

US_TOP50_WATCHLIST_PATH = BASE_DIR / "configs" / "us_top50_watchlist.txt"
TW_TOP100_WATCHLIST_PATH = BASE_DIR / "configs" / "tw_top100_watchlist.txt"
DAILY_WATCHLIST_PATH = BASE_DIR / "configs" / "daily_watchlist.txt"

# Dual share classes to collapse to a single canonical ticker
_US_DUAL_CLASS_EXCLUDE = {"GOOG", "BRK-A", "FOX", "NWS"}


def _fetch_single_market_cap(sym: str) -> Tuple[str, float]:
    """Return (sym, market_cap_usd) via yfinance fast_info; returns 0.0 on failure."""
    try:
        fi = yf.Ticker(sym).fast_info
        mc = fi.get("marketCap") if hasattr(fi, "get") else getattr(fi, "market_cap", 0.0)
        if mc and float(mc) > 0.0:
            return sym, float(mc)
    except Exception:
        pass
    return sym, 0.0


def fetch_live_us_top50(timeout_sec: int = 12, max_workers: int = 12) -> Tuple[List[str], str]:
    """Fetch live S&P 100 + Nasdaq-100 candidates and rank top 50 strictly by market cap."""
    sp100_raw, sp_src = fetch_live_us_top100(timeout_sec=timeout_sec)
    candidates = [
        s
        for s in dict.fromkeys(sp100_raw + DEFAULT_US_TOP_100)
        if s not in _US_DUAL_CLASS_EXCLUDE
    ]

    caps: Dict[str, float] = {}
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_fetch_single_market_cap, sym) for sym in candidates]
            for fut in as_completed(futs):
                sym, mc = fut.result()
                if mc > 0.0:
                    caps[sym] = mc
    except Exception as exc:
        logger.warning("US market-cap ranking failed: %s", exc)

    if len(caps) >= 45:
        ranked = sorted(caps.keys(), key=lambda s: caps[s], reverse=True)
        return ranked[:50], f"live_mcap_top50 ({sp_src})"

    logger.info("Falling back to curated DEFAULT_US_TOP_100[:50] (only %d live caps)", len(caps))
    return list(DEFAULT_US_TOP_100[:50]), "builtin_curated_us50"


def _write_single_market_file(path: Path, header_lines: List[str], tickers: List[str]) -> bool:
    """Write watchlist file if ticker content changed; returns True if modified."""
    body = "\n".join(header_lines) + "\n" + "\n".join(tickers) + "\n"
    old_tickers: List[str] = []
    if path.exists():
        old_tickers = [
            ln.strip().upper()
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    if old_tickers == [t.upper() for t in tickers]:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return True


def sync_top_watchlists(
    us_top_n: int = 50,
    tw_top_n: int = 100,
    update_daily: bool = True,
) -> Dict[str, object]:
    """Refresh US Top-50, TW Top-100, and optionally daily_watchlist.txt."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    us_list, us_src = fetch_live_us_top50()
    us_list = us_list[:us_top_n]

    tw_list, tw_src = fetch_live_tw_top100()
    tw_list = tw_list[:tw_top_n]

    us_changed = _write_single_market_file(
        US_TOP50_WATCHLIST_PATH,
        [
            f"# 美股前 {len(us_list)} 大上市權值股（依即時市值動態排序，供 C2_v13 實戰與嚴格雙軌驗證）",
            f"# 最後動態更新時間：{ts} | 來源：{us_src}",
        ],
        us_list,
    )

    tw_changed = _write_single_market_file(
        TW_TOP100_WATCHLIST_PATH,
        [
            f"# 台股前 {len(tw_list)} 大上市權值股（台灣 50 核心 + TWSE 即時熱門中大型股，供 C2_v13 實戰與嚴格雙軌驗證）",
            f"# 最後動態更新時間：{ts} | 來源：{tw_src}",
        ],
        tw_list,
    )

    daily_changed = False
    if update_daily:
        combined = us_list + tw_list
        daily_changed = _write_single_market_file(
            DAILY_WATCHLIST_PATH,
            [
                "# 每日週一至週五早上 08:45 自動掃描觀察清單（美股前 50 大 + 台股前 100 大，每行一檔）",
                f"# 最後動態更新時間：{ts} | US({len(us_list)}): {us_src} | TW({len(tw_list)}): {tw_src}",
                "# 系統將於每日自動掃描前同步最新台美股前百大變動",
                "",
            ],
            combined,
        )

    return {
        "us_count": len(us_list),
        "us_source": us_src,
        "us_changed": us_changed,
        "tw_count": len(tw_list),
        "tw_source": tw_src,
        "tw_changed": tw_changed,
        "daily_changed": daily_changed,
        "us_top10": us_list[:10],
        "tw_top10": tw_list[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync US Top-50 & TW Top-100 watchlists dynamically.")
    parser.add_argument("--no-daily", action="store_true", help="Do not overwrite configs/daily_watchlist.txt")
    args = parser.parse_args()

    res = sync_top_watchlists(update_daily=not args.no_daily)
    print(
        f"[top_universe_sync] US={res['us_count']} ({res['us_source']}, changed={res['us_changed']}) | "
        f"TW={res['tw_count']} ({res['tw_source']}, changed={res['tw_changed']}) | "
        f"daily_changed={res['daily_changed']}"
    )
    print(f"  US Top-10: {', '.join(res['us_top10'])}")
    print(f"  TW Top-10: {', '.join(res['tw_top10'])}")


if __name__ == "__main__":
    main()
