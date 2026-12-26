"""Unit tests for 0-quota deterministic Composite Score (綜合分數 — Pillars 1, 3, 4, no AI)."""

from __future__ import annotations

from models.schemas import PointInTimeFundamentals
from services.fundamental_fetcher import (
    compute_deterministic_composite_score,
    compute_deterministic_pillars_134,
)


def test_deterministic_composite_score_healthy_vs_overheated():
    healthy = PointInTimeFundamentals(
        latest_revenue_yoy=0.20,
        revenue_acceleration=0.05,
        fcf_is_positive_and_growing=True,
        pe_1y_percentile=55.0,
        ma200_extension_pct=0.15,
        insider_net_sell_90d_flag=False,
    )
    res_ok = compute_deterministic_composite_score(quant_score=70.0, fundamentals=healthy, threshold=65.0)
    assert res_ok.p1_fundamental is not None and res_ok.p1_fundamental >= 90.0
    assert res_ok.p3_valuation == 82.0
    assert res_ok.p4_crowding == 85.0
    assert res_ok.composite_score >= 75.0
    assert res_ok.passed_threshold is True

    overheated = PointInTimeFundamentals(
        latest_revenue_yoy=-0.10,
        fcf_is_positive_and_growing=False,
        gross_margin_yoy_change=-0.05,
        pe_1y_percentile=96.0,
        ma200_extension_pct=0.45,
        insider_net_sell_90d_flag=True,
    )
    res_bad = compute_deterministic_composite_score(quant_score=65.0, fundamentals=overheated, threshold=65.0)
    assert res_bad.p3_valuation == 35.0
    assert res_bad.p4_crowding == 20.0
    assert res_bad.composite_score < 50.0
    assert res_bad.passed_threshold is False


def test_deterministic_composite_score_fallback_when_no_fundamentals():
    p1, p3, p4 = compute_deterministic_pillars_134(None)
    assert (p1, p3, p4) == (None, None, None)

    res = compute_deterministic_composite_score(quant_score=72.0, fundamentals=None, threshold=65.0)
    assert res.fundamental_score is None
    assert res.composite_score == 72.0
    assert res.passed_threshold is True


def test_deterministic_composite_score_never_expands_p4_alone_when_p1_p3_missing():
    # Simulates TW historical cutoff where yfinance lacks statements (P1=None, P3=None)
    # and a strong stock has high MA200 extension (>35% -> P4=35). Must fall back to quant_score!
    p4_only = PointInTimeFundamentals(ma200_extension_pct=0.55)
    res = compute_deterministic_composite_score(quant_score=78.0, fundamentals=p4_only, threshold=65.0)
    assert res.p1_fundamental is None
    assert res.p3_valuation is None
    assert res.p4_crowding == 35.0
    assert res.fundamental_score is None
    assert res.composite_score == 78.0
    assert res.passed_threshold is True
