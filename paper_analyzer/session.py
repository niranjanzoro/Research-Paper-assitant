"""Presentation-only Streamlit session state helpers (never an auth/storage boundary)."""

from __future__ import annotations

from typing import Any


def init_session_state(session_state: Any) -> None:
    """Initialize UI-only keys in st.session_state."""
    defaults = {
        "selected_paper_ids": [],
        "active_paper_id": None,
        "beginner_mode": False,
        "qa_history": [],
        "analysis_results": {},
        "comparison_result": None,
        "last_job_id": None,
        "compatibility_diff": None,
    }
    for k, v in defaults.items():
        if k not in session_state:
            session_state[k] = v
