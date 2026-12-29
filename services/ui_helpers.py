"""Shared mobile-friendly Streamlit UI helpers."""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st


def mobile_switch(
    label: str,
    value: bool = False,
    key: Optional[str] = None,
    help: Optional[str] = None,
    container: Any = None,
) -> bool:
    """Native HTML <button>-backed boolean switch.

    Streamlit's built-in `st.toggle` and `st.checkbox` both wrap BaseWeb's
    hidden `<input type="checkbox">` inside `<label data-baseweb="checkbox">`,
    which ignores touch taps in certain mobile WebViews / PWA Desktop-Site
    modes (e.g. Samsung Android in Streamlit Cloud iframe). Using a native
    `st.button` with `on_click` keeps 100% identical `st.session_state[key]`
    semantics while guaranteeing instant single-tap response on all phones.
    """
    target = container if container is not None else st
    state_key = key or f"_mobile_sw_{abs(hash(label))}"
    if state_key not in st.session_state:
        st.session_state[state_key] = bool(value)

    def _flip() -> None:
        st.session_state[state_key] = not bool(st.session_state.get(state_key, value))

    is_on = bool(st.session_state[state_key])
    btn_label = f"☑️ {label}" if is_on else f"⬜ {label}"
    target.button(
        btn_label,
        key=f"{state_key}__btn",
        help=help,
        on_click=_flip,
        type="secondary",
        width="stretch",
    )
    return bool(st.session_state[state_key])
