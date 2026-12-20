"""Unit tests for daily watchlist local overwrite and GitHub Contents API sync."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from services.watchlist_sync import format_daily_watchlist_content, update_daily_watchlist


def test_format_daily_watchlist_deduplicates_and_uppercases() -> None:
    text = format_daily_watchlist_content(["klac", "LRCX", "KLAC", "  mu "], market="US", source_note="test")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert lines == ["KLAC", "LRCX", "MU"]


def test_update_daily_watchlist_local_only_without_token(tmp_path: Path) -> None:
    target = tmp_path / "daily_watchlist.txt"
    res = update_daily_watchlist(
        ["KLAC", "LRCX", "WMT"],
        market="US",
        local_path=target,
        github_token="",
    )
    assert res["local_saved"] is True
    assert res["github_synced"] is False
    assert res["has_token"] is False
    assert res["tickers"] == ["KLAC", "LRCX", "WMT"]
    written = [ln for ln in target.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    assert written == ["KLAC", "LRCX", "WMT"]


def test_update_daily_watchlist_syncs_to_github_with_token(tmp_path: Path) -> None:
    target = tmp_path / "daily_watchlist.txt"

    get_resp = MagicMock()
    get_resp.__enter__.return_value = io.BytesIO(json.dumps({"sha": "abc123sha"}).encode("utf-8"))

    put_resp = MagicMock()
    put_resp.__enter__.return_value = io.BytesIO(
        json.dumps({"commit": {"html_url": "https://github.com/u/r/commit/def456"}}).encode("utf-8")
    )

    with patch("services.watchlist_sync.urllib.request.urlopen", side_effect=[get_resp, put_resp]) as mock_open:
        res = update_daily_watchlist(
            ["NVDA", "PLTR"],
            market="US",
            local_path=target,
            github_token="ghp_test_token",
            github_repo="u/r",
            github_branch="main",
        )

    assert mock_open.call_count == 2
    assert res["local_saved"] is True
    assert res["github_synced"] is True
    assert res["commit_url"] == "https://github.com/u/r/commit/def456"
    assert res["github_error"] is None


def test_update_daily_watchlist_rejects_empty_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        update_daily_watchlist([], local_path=tmp_path / "daily_watchlist.txt", github_token="")


def test_sync_repo_file_to_github_records_status_and_handles_missing_token() -> None:
    from services.watchlist_sync import LAST_SYNC_STATUS, sync_repo_file_to_github

    res = sync_repo_file_to_github(
        rel_path="data/historical_ledger.json",
        content_text="[]",
        commit_message="test",
        github_token="",
    )
    assert res["ok"] is False
    assert res["skipped"] is True
    assert LAST_SYNC_STATUS["data/historical_ledger.json"]["skipped"] is True
