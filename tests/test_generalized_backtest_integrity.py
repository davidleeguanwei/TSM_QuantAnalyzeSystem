"""Parametrized & property-based integrity tests for generalized fundamentals, masking, and pillars."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List

import pandas as pd
import pytest

from engines.ai_evaluator import compute_dynamic_pillar_weights
from engines.backtester import anonymize_text, assert_no_entity_leakage
from models.schemas import PillarScoreBreakdown
from services.fundamental_fetcher import (
    CAPEX_XBRL_TAGS,
    DILUTED_EPS_XBRL_TAGS,
    OPERATING_CF_XBRL_TAGS,
    REVENUE_XBRL_TAGS,
    extract_sec_quarterly_series,
    fetch_point_in_time_fundamentals,
)


def _build_synthetic_sec_company_facts(
    rev_tag: str,
    capex_tag: str,
    base_rev: float = 10_000_000_000.0,
    quarterly_growth: float = 0.04,
) -> Dict[str, Any]:
    """Generate realistic multi-year SEC EDGAR XBRL Company Facts (2021-2025) with YTD cashflows.

    Includes:
      - Standalone Q1/Q2/Q3 revenue & EPS (10-Q) + FY annual (10-K) so Q4 must be derived via FY - 9M.
      - Cumulative YTD Operating Cash Flow & CapEx (3M, 6M, 9M, 12M) matching real SEC 10-Q/10-K filings.
      - Poisoned future filings (2024 Q2/Q3/Q4, 2025) with absurd values to catch any lookahead leak.
    """
    rev_entries: List[Dict[str, Any]] = []
    ocf_entries: List[Dict[str, Any]] = []
    capex_entries: List[Dict[str, Any]] = []
    eps_entries: List[Dict[str, Any]] = []

    q_spans = [
        ((1, 1), (3, 31), (5, 5), "10-Q"),
        ((4, 1), (6, 30), (8, 5), "10-Q"),
        ((7, 1), (9, 30), (11, 5), "10-Q"),
        ((10, 1), (12, 31), (2, 15), "10-K"),  # filed in year + 1
    ]

    q_idx = 0
    for year in (2021, 2022, 2023, 2024):
        fy_start = date(year, 1, 1)
        ytd_rev = 0.0
        ytd_ocf = 0.0
        ytd_capex = 0.0
        ytd_eps = 0.0

        for q_num, ((sm, sd), (em, ed), (fm, fd), form) in enumerate(q_spans, start=1):
            q_start = date(year, sm, sd)
            q_end = date(year, em, ed)
            filed_year = year + 1 if q_num == 4 else year
            filed_dt = date(filed_year, fm, fd)

            # Poison any filing after 2024-06-30 with absurd values to prove zero lookahead
            is_poison = filed_dt > date(2024, 6, 30)
            q_rev = 9.99e14 if is_poison else base_rev * ((1.0 + quarterly_growth) ** q_idx)
            q_ocf = -9.99e14 if is_poison else q_rev * 0.28
            q_capex = 9.99e14 if is_poison else q_rev * 0.06
            q_eps = 9999.0 if is_poison else 1.50 * ((1.0 + quarterly_growth) ** q_idx)

            ytd_rev += q_rev
            ytd_ocf += q_ocf
            ytd_capex += q_capex
            ytd_eps += q_eps

            # Standalone Q1-Q3 + YTD 6M/9M/12M (mimicking actual SEC EDGAR 10-Q/10-K filings)
            if q_num <= 3:
                rev_entries.append(
                    {
                        "start": q_start.isoformat(),
                        "end": q_end.isoformat(),
                        "val": round(q_rev, 2),
                        "filed": filed_dt.isoformat(),
                        "form": form,
                    }
                )
                eps_entries.append(
                    {
                        "start": q_start.isoformat(),
                        "end": q_end.isoformat(),
                        "val": round(q_eps, 4),
                        "filed": filed_dt.isoformat(),
                        "form": form,
                    }
                )
            # Always emit cumulative YTD from fy_start (3M, 6M, 9M, 12M) for OCF, CapEx, Rev, EPS
            rev_entries.append(
                {
                    "start": fy_start.isoformat(),
                    "end": q_end.isoformat(),
                    "val": round(ytd_rev, 2),
                    "filed": filed_dt.isoformat(),
                    "form": form,
                }
            )
            eps_entries.append(
                {
                    "start": fy_start.isoformat(),
                    "end": q_end.isoformat(),
                    "val": round(ytd_eps, 4),
                    "filed": filed_dt.isoformat(),
                    "form": form,
                }
            )
            ocf_entries.append(
                {
                    "start": fy_start.isoformat(),
                    "end": q_end.isoformat(),
                    "val": round(ytd_ocf, 2),
                    "filed": filed_dt.isoformat(),
                    "form": form,
                }
            )
            capex_entries.append(
                {
                    "start": fy_start.isoformat(),
                    "end": q_end.isoformat(),
                    "val": round(ytd_capex, 2),
                    "filed": filed_dt.isoformat(),
                    "form": form,
                }
            )
            q_idx += 1

    return {
        "facts": {
            "us-gaap": {
                rev_tag: {"units": {"USD": rev_entries}},
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": ocf_entries}},
                capex_tag: {"units": {"USD": capex_entries}},
                "EarningsPerShareDiluted": {"units": {"USD/shares": eps_entries}},
            }
        }
    }


@pytest.mark.parametrize(
    "ticker,name,extra_names,raw_text",
    [
        (
            "LLY",
            "Eli Lilly and Company",
            ["Eli Lilly"],
            "Eli Lilly and Company (NYSE: LLY) reported 2024 Q1 earnings; Eli Lilly raised guidance as Lilly shares hit $820.50.",
        ),
        (
            "NVDA",
            "NVIDIA Corporation",
            ["Nvidia"],
            "NVIDIA Corporation (NASDAQ: NVDA) surged in 2024 as Nvidia unveiled new AI accelerators.",
        ),
        (
            "GOOGL",
            "Alphabet Inc.",
            ["Alphabet"],
            "Alphabet Inc. (GOOGL) cloud division expanded in 2024; analysts raised Alphabet targets above $190.00.",
        ),
        (
            "2330.TW",
            "台積電",
            ["台灣積體電路製造股份有限公司"],
            "台灣積體電路製造股份有限公司（2330.TW）於 2024 年法說會指出，台積電 (2330) 先進製程毛利率穩健，收盤價 950 元。",
        ),
    ],
)
def test_generalized_entity_masking_and_leakage_scanner(
    ticker: str,
    name: str,
    extra_names: List[str],
    raw_text: str,
):
    """1. Parametrized test across multi-word, single-word, punctuated, and CJK entities."""
    # Scanner MUST detect leakage on unmasked raw text
    with pytest.raises(ValueError, match="entity leakage detected"):
        assert_no_entity_leakage(raw_text, ticker=ticker, name=name, extra_names=extra_names, check_years=True)

    # After generalized anonymization, scanner MUST pass with zero leaked stems, tickers, or years
    masked = anonymize_text(
        raw_text,
        ticker=ticker,
        name=name,
        alias="ASSET_01",
        mask_prices=True,
        extra_names=extra_names,
    )
    assert "目標公司 (ASSET_01)" in masked
    assert_no_entity_leakage(masked, ticker=ticker, name=name, extra_names=extra_names, check_years=True)


@pytest.mark.parametrize(
    "industry,ticker,rev_tag,capex_tag",
    [
        ("Tech", "TECH_CO", "RevenueFromContractWithCustomerExcludingAssessedTax", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("Healthcare", "HLTH_CO", "Revenues", "PaymentsToAcquireProductiveAssets"),
        ("Retail", "RETL_CO", "SalesRevenueNet", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("Industrial", "INDL_CO", "SalesRevenueGoodsNet", "PaymentsForCapitalImprovements"),
    ],
)
@pytest.mark.parametrize("eval_date", ["2023-12-31", "2024-06-30"])
def test_cross_industry_cross_cutoff_sec_zero_lookahead_and_coverage(
    industry: str,
    ticker: str,
    rev_tag: str,
    capex_tag: str,
    eval_date: str,
):
    """2. Parametrized cross-industry & cross-cutoff SEC XBRL zero-lookahead and non-N/A coverage test."""
    facts = _build_synthetic_sec_company_facts(rev_tag=rev_tag, capex_tag=capex_tag)
    t0_date = date.fromisoformat(eval_date)

    # Verify strict zero-lookahead invariant (filed_date <= T0) across all extracted XBRL series
    for tag_list, units in (
        (REVENUE_XBRL_TAGS, ("USD",)),
        (OPERATING_CF_XBRL_TAGS, ("USD",)),
        (CAPEX_XBRL_TAGS, ("USD",)),
        (DILUTED_EPS_XBRL_TAGS, ("USD/shares",)),
    ):
        extracted = extract_sec_quarterly_series(facts, tag_list, t0_date=t0_date, preferred_units=units)
        assert len(extracted) >= 5, f"{industry} @ {eval_date}: expected >=5 quarters, got {len(extracted)}"
        for q_end, val, filed_dt in extracted:
            assert filed_dt <= t0_date, f"Lookahead violation! {industry} filed {filed_dt} > T0 {t0_date}"
            assert q_end <= t0_date

    # Build 2.5 years of synthetic prices covering 2022-01-03 through 2024-12-31
    bdates = pd.bdate_range(start="2022-01-03", periods=750)
    prices_df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in bdates],
            "close": [150.0 + i * 0.15 for i in range(len(bdates))],
        }
    )

    snap = fetch_point_in_time_fundamentals(
        ticker=ticker,
        market="US",
        eval_date=eval_date,
        prices_df=prices_df,
        sec_company_facts=facts,
    )

    # All core fundamental & valuation fields must be non-N/A and within realistic bounds (no poison leakage)
    assert snap.latest_revenue_yoy is not None
    assert 0.05 <= snap.latest_revenue_yoy <= 0.35
    assert snap.free_cash_flow_ttm is not None and snap.free_cash_flow_ttm > 0.0
    assert snap.fcf_margin is not None and 0.10 <= snap.fcf_margin <= 0.35
    assert snap.fcf_is_positive_and_growing is True
    assert snap.ttm_pe_at_t0 is not None and 5.0 <= snap.ttm_pe_at_t0 <= 120.0
    assert snap.pe_1y_percentile is not None and 0.0 <= snap.pe_1y_percentile <= 100.0
    assert snap.ma200_extension_pct is not None


def test_dynamic_pillar_weight_redistribution():
    """3. Verify active pillar weights dynamically sum to 100% when some pillars are missing."""
    full = PillarScoreBreakdown(
        fundamental_quality_score=85.0,
        expectation_news_score=80.0,
        valuation_margin_score=70.0,
        crowding_extension_score=75.0,
    )
    w_full = compute_dynamic_pillar_weights(full)
    assert sum(w_full.values()) == pytest.approx(1.0)
    assert w_full["fundamental_quality_score"] == pytest.approx(0.35)

    # ETF / TW stock lacking Pillar 1 & Pillar 3 -> remaining Pillars 2 & 4 redistribute proportionally
    partial = PillarScoreBreakdown(
        fundamental_quality_score=None,
        expectation_news_score=80.0,
        valuation_margin_score=None,
        crowding_extension_score=70.0,
    )
    w_partial = compute_dynamic_pillar_weights(partial)
    assert set(w_partial.keys()) == {"expectation_news_score", "crowding_extension_score"}
    assert sum(w_partial.values()) == pytest.approx(1.0)
    assert w_partial["expectation_news_score"] == pytest.approx(0.30 / 0.45)
    assert w_partial["crowding_extension_score"] == pytest.approx(0.15 / 0.45)
