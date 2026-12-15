"""Cached reads from the database that more than one page uses.

These run on the main engine with fixed SQL only. Model-written SQL never comes through here:
it goes through safe_sql.safe_execute().
"""
from __future__ import annotations

import streamlit as st
from sqlalchemy import text

from db import get_engine


@st.cache_data(ttl=600, show_spinner=False)
def stats() -> dict[str, int]:
    """How much is in the database: articles, journals, authors and MeSH terms."""
    with get_engine().connect() as c:
        return {
            "articles": c.execute(text("SELECT COUNT(*) FROM articles")).scalar(),
            "journals": c.execute(text("SELECT COUNT(*) FROM journals")).scalar(),
            "authors": c.execute(text("SELECT COUNT(*) FROM authors")).scalar(),
            "mesh": c.execute(text("SELECT COUNT(*) FROM mesh_terms")).scalar(),
        }


def article_count() -> int | None:
    """The number of articles, or None when the database can't be reached."""
    try:
        return stats()["articles"]
    except Exception:
        return None
