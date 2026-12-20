"""Unit tests for the Top 100 Green/Yellow Portfolio Discovery engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from engines.quant_filter import compute_newey_west_hac_ttest
from engines.top100_discovery import (
    DEFAULT_TW_TOP_100,
    DEFAULT_US_TOP_100,
    fast_hac_t_batch,
    load_latest_discovery_report,
)


def test_default_top100_universes_have_100_unique_tickers() -> None:
    assert len(DEFAULT_US_TOP_100) == 100
    assert len(set(DEFAULT_US_TOP_100)) == 100
    assert len(DEFAULT_TW_TOP_100) == 100
    assert len(set(DEFAULT_TW_TOP_100)) == 100


def test_fast_hac_t_batch_matches_scalar_newey_west() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.001, scale=0.015, size=(5, 650))
    t_vec, p_vec = fast_hac_t_batch(X)
    for idx in range(X.shape[0]):
        t_ref, p_ref = compute_newey_west_hac_ttest(X[idx])
        assert abs(float(t_vec[idx]) - t_ref) < 1e-6
        assert abs(float(p_vec[idx]) - p_ref) < 5e-4


def test_load_latest_discovery_report_roundtrip(tmp_path: Path) -> None:
    missing = load_latest_discovery_report(tmp_path / "nonexistent.json")
    assert missing is None

    sample_path = tmp_path / "sample_discovery.json"
    sample_payload = {
        "generated_at": "2026-12-21 00:05:00",
        "params": {"eval_years": 5, "holding_days": 21, "max_single_weight": 1.0},
        "markets": {"US": {"top_portfolios": []}, "TW": {"top_portfolios": []}},
    }
    sample_path.write_text(json.dumps(sample_payload), encoding="utf-8")
    loaded = load_latest_discovery_report(sample_path)
    assert loaded == sample_payload
