"""agent.telemetry: one row per question, for the metrics (Part 4), the app's feedback and the daily limits.

User ids are stored hashed. Guests' ids start with "guest:", so guest questions can be counted together.
"""
from __future__ import annotations

from sqlalchemy import text

COLUMNS = ("run_id", "user_id", "thread_id", "question", "route", "model", "final_sql", "ok", "error",
           "row_count", "sql_tries", "llm_calls", "input_tokens", "output_tokens", "cost_usd", "seconds")


def _engine(engine):
    if engine is None:
        from db import get_engine
        engine = get_engine()
    return engine


def record(row: dict, engine=None) -> int:
    """Insert one row (missing columns are NULL) and return its id."""
    values = {c: row.get(c) for c in COLUMNS}
    with _engine(engine).begin() as c:
        return c.execute(text(f"INSERT INTO agent.telemetry ({', '.join(COLUMNS)}) "
                              f"VALUES ({', '.join(':' + c for c in COLUMNS)}) RETURNING id"), values).scalar_one()


def set_feedback(row_id: int, value: int, note: str | None = None, engine=None) -> None:
    """A thumbs up (1) or down (-1) on one answer, with an optional note."""
    if value not in (1, -1):
        raise ValueError("feedback is 1 or -1")
    with _engine(engine).begin() as c:
        c.execute(text("UPDATE agent.telemetry SET feedback = :v, feedback_note = :n WHERE id = :i"),
                  {"v": value, "n": (note or "").strip()[:500] or None, "i": row_id})


def questions_today(user_key: str, engine=None) -> int:
    """Questions this user (their hashed telemetry id) asked since midnight UTC."""
    with _engine(engine).connect() as c:
        return c.execute(text("""SELECT COUNT(*) FROM agent.telemetry WHERE user_id = :u
            AND created_at >= date_trunc('day', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc'"""),
                         {"u": user_key}).scalar_one()


def guest_questions_today(engine=None) -> int:
    """Questions all guests together asked since midnight UTC."""
    with _engine(engine).connect() as c:
        return c.execute(text("""SELECT COUNT(*) FROM agent.telemetry WHERE user_id LIKE 'guest:%'
            AND created_at >= date_trunc('day', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc'""")).scalar_one()
