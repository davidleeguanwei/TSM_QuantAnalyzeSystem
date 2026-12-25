"""Helper to overwrite `configs/daily_watchlist.txt` locally and optionally sync to GitHub.

Using GitHub's REST Contents API allows Streamlit Community Cloud (whose local disk is
ephemeral) to commit watchlist updates directly to `main` so the 09:00 GitHub Actions
daily scan picks up the new watchlist automatically without manual GitHub editing.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import BASE_DIR
from models.schemas import MarketType

DAILY_WATCHLIST_PATH = BASE_DIR / "configs" / "daily_watchlist.txt"
DEFAULT_GITHUB_REPO = "davidleeguanwei/TSM_QuantAnalyzeSystem"
DEFAULT_GITHUB_BRANCH = "main"
REPO_WATCHLIST_REL_PATH = "configs/daily_watchlist.txt"

# In-memory tracker of most recent GitHub sync status per repo-relative path
LAST_SYNC_STATUS: Dict[str, Dict[str, Any]] = {}


def _read_key_from_dotenv(key_name: str, dotenv_path: Path = BASE_DIR / ".env") -> str:
    """Safely read a single key from local `.env` without modifying process environment."""
    if not dotenv_path.exists():
        return ""
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    except Exception:
        return ""
    return ""


def resolve_github_token(explicit_token: Optional[str] = None) -> str:
    """Resolve GITHUB_TOKEN from explicit arg, env var, local `.env`, or Streamlit secrets."""
    if explicit_token is not None:
        return explicit_token.strip()
    env_tok = os.getenv("GITHUB_TOKEN", "").strip()
    if env_tok:
        return env_tok
    dotenv_tok = _read_key_from_dotenv("GITHUB_TOKEN")
    if dotenv_tok:
        return dotenv_tok
    try:
        import streamlit as st

        return str(st.secrets.get("GITHUB_TOKEN", "")).strip()
    except Exception:
        return ""


def sync_repo_file_to_github(
    rel_path: str,
    content_text: str,
    commit_message: str,
    github_token: Optional[str] = None,
    github_repo: Optional[str] = None,
    github_branch: Optional[str] = None,
) -> Dict[str, Any]:
    """Safely push a UTF-8 text/JSON file to the private GitHub repository if GITHUB_TOKEN is set.

    Never raises: returns a structured status dict and caches it in `LAST_SYNC_STATUS[rel_path]`.
    """
    token = resolve_github_token(github_token)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not token:
        status = {
            "ok": False,
            "skipped": True,
            "has_token": False,
            "commit_url": None,
            "error": None,
            "synced_at": ts,
        }
        LAST_SYNC_STATUS[rel_path] = status
        return status

    repo = (github_repo or os.getenv("GITHUB_REPO", DEFAULT_GITHUB_REPO)).strip()
    branch = (github_branch or os.getenv("GITHUB_BRANCH", DEFAULT_GITHUB_BRANCH)).strip()
    res = _sync_file_to_github(
        content_text=content_text,
        github_token=token,
        repo=repo,
        branch=branch,
        rel_path=rel_path,
        commit_message=commit_message,
    )
    status = {
        "ok": bool(res.get("ok")),
        "skipped": False,
        "has_token": True,
        "commit_url": res.get("commit_url"),
        "error": res.get("error"),
        "synced_at": ts,
    }
    LAST_SYNC_STATUS[rel_path] = status
    return status


def format_daily_watchlist_content(
    tickers: List[str],
    market: Optional[MarketType] = None,
    source_note: str = "",
) -> str:
    """Format a clean, deduplicated `configs/daily_watchlist.txt` payload."""
    cleaned: List[str] = []
    seen = set()
    for raw in tickers:
        sym = raw.strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        cleaned.append(sym)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    mkt_label = f" ({market})" if market else ""
    note_line = f"# 更新來源：{source_note}\n" if source_note else ""
    header = (
        "# 每日週一至週五早上 09:00 自動掃描自訂觀察清單（每行一檔，# 開頭為註解）\n"
        f"# 最後由系統介面更新時間：{ts}{mkt_label}\n"
        f"{note_line}\n"
    )
    return header + "\n".join(cleaned) + "\n"


def _sync_file_to_github(
    content_text: str,
    github_token: str,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    rel_path: str = REPO_WATCHLIST_REL_PATH,
    commit_message: str = "chore(watchlist): update daily watchlist from dashboard",
    timeout_sec: int = 15,
) -> TupleResult:
    """Create or update a file in a GitHub repository via the REST Contents API."""
    api_url = f"https://api.github.com/repos/{repo}/contents/{rel_path}"
    headers = {
        "Authorization": f"Bearer {github_token.strip()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "TSM-QuantAnalyzeSystem-UI",
        "Content-Type": "application/json",
    }

    # 1. Fetch current file SHA (required by GitHub API for updating an existing file)
    existing_sha: Optional[str] = None
    try:
        get_req = urllib.request.Request(f"{api_url}?ref={branch}", headers=headers, method="GET")
        with urllib.request.urlopen(get_req, timeout=timeout_sec) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            existing_sha = meta.get("sha")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
            return {"ok": False, "commit_url": None, "error": f"GitHub API 讀取失敗 (HTTP {exc.code}): {detail}"}
    except Exception as exc:
        return {"ok": False, "commit_url": None, "error": f"無法連線至 GitHub API: {exc}"}

    # 2. PUT updated content
    payload: Dict[str, Any] = {
        "message": commit_message,
        "content": base64.b64encode(content_text.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if existing_sha:
        payload["sha"] = existing_sha

    try:
        put_req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=timeout_sec) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            commit_url = (res.get("commit") or {}).get("html_url")
            return {"ok": True, "commit_url": commit_url, "error": None}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:240]
        return {"ok": False, "commit_url": None, "error": f"GitHub API 寫入失敗 (HTTP {exc.code}): {detail}"}
    except Exception as exc:
        return {"ok": False, "commit_url": None, "error": f"GitHub API 寫入失敗: {exc}"}


TupleResult = Dict[str, Any]


def update_daily_watchlist(
    tickers: List[str],
    market: Optional[MarketType] = None,
    source_note: str = "嚴格雙軌 Walk-Forward 驗證頁面",
    local_path: Path = DAILY_WATCHLIST_PATH,
    github_token: Optional[str] = None,
    github_repo: Optional[str] = None,
    github_branch: Optional[str] = None,
) -> Dict[str, Any]:
    """Overwrite `configs/daily_watchlist.txt` locally and sync to GitHub if token is provided."""
    cleaned = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if not cleaned:
        raise ValueError("觀察名單不可為空。")

    content = format_daily_watchlist_content(cleaned, market=market, source_note=source_note)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(content, encoding="utf-8")

    token = (github_token if github_token is not None else os.getenv("GITHUB_TOKEN", "")).strip()
    repo = (github_repo or os.getenv("GITHUB_REPO", DEFAULT_GITHUB_REPO)).strip()
    branch = (github_branch or os.getenv("GITHUB_BRANCH", DEFAULT_GITHUB_BRANCH)).strip()

    if not token:
        return {
            "local_saved": True,
            "github_synced": False,
            "has_token": False,
            "commit_url": None,
            "github_error": None,
            "tickers": cleaned,
            "local_path": str(local_path),
        }

    sync_res = _sync_file_to_github(
        content_text=content,
        github_token=token,
        repo=repo,
        branch=branch,
        commit_message=f"chore(watchlist): update daily watchlist to {len(cleaned)} tickers via UI",
    )
    return {
        "local_saved": True,
        "github_synced": bool(sync_res["ok"]),
        "has_token": True,
        "commit_url": sync_res.get("commit_url"),
        "github_error": sync_res.get("error"),
        "tickers": cleaned,
        "local_path": str(local_path),
    }
