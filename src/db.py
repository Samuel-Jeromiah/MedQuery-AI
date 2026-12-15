"""Shared DB engines.

get_engine()          the owner connection (DATABASE_URL), for the app's own fixed
                      queries (Search, Detail) and the ETL.
get_readonly_engine() the read-only user (DATABASE_URL_READONLY), the only engine
                      that runs model-written SQL. It refuses to fall back to the
                      owner connection unless MEDQUERY_MODE=pipeline.

Plain functools caches, not Streamlit's, so tests, scripts and the agent can use
them outside the app.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class ReadOnlyNotConfigured(RuntimeError):
    """DATABASE_URL_READONLY is missing, so model-written SQL can't run."""


def readonly_url() -> str:
    """The read-only user's URL. Fails closed when it isn't set."""
    url = os.getenv("DATABASE_URL_READONLY", "").strip()
    if url:
        return url
    if os.getenv("MEDQUERY_MODE", "agent").strip().lower() == "pipeline":
        return os.environ["DATABASE_URL"]  # old one-pass mode: owner URL, still in a read-only transaction
    raise ReadOnlyNotConfigured(
        "DATABASE_URL_READONLY is not set. Run `python scripts/setup_agent_db.py` once to create "
        "the read-only database user, then restart the app."
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Full-access engine - used for UI reads against owned tables."""
    return create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_readonly_engine() -> Engine:
    """Read-only engine - used to execute model-written SQL safely.

    At most 5 connections, matching the database user's CONNECTION LIMIT.
    """
    return create_engine(readonly_url(), pool_pre_ping=True, pool_size=3, max_overflow=2)
