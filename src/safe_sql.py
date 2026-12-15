"""The one way SQL from the Q&A and the agent reaches the database.

    result = safe_execute("SELECT COUNT(*) FROM articles")

1. sql_guard.validate_sql() checks it. If that fails, nothing reaches the database.
2. The checked SQL runs as the read-only user (DATABASE_URL_READONLY), inside a
   read-only transaction with a 5-second limit, fetching at most max_rows rows.
3. A database error comes back as text: PostgreSQL's message, plus its DETAIL
   and HINT lines when it gives them, so a retry sees exactly what went wrong.

params is only for the templates written in this codebase. Their SQL is checked
the same way, then runs as written, with the values bound by the driver.
Model-written SQL never has params, so what runs is the SQL regenerated from
the checked parse tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from queries import run_readonly_query
from sql_guard import SQLValidationError, validate_sql

DEFAULT_MAX_ROWS = 1000
STATEMENT_TIMEOUT_MS = 5000


@dataclass
class ExecResult:
    sql: str                        # the SQL that ran, or the SQL that was refused
    df: pd.DataFrame | None = None
    error: str | None = None        # the check's reason, or the database's error
    blocked: bool = False           # True when the check refused it: nothing reached the database
    truncated: bool = False         # True when there were more than max_rows rows

    @property
    def ok(self) -> bool:
        return self.error is None


def db_error_text(exc: BaseException) -> str:
    """PostgreSQL's own error message, with its DETAIL and HINT lines when it gives them."""
    orig = getattr(exc, "orig", None) or exc
    diag = getattr(orig, "diag", None)
    primary = getattr(diag, "message_primary", None)
    if not primary:
        lines = str(orig).strip().splitlines()
        return lines[0] if lines else type(orig).__name__
    parts = [primary]
    if diag.message_detail:
        parts.append(f"DETAIL: {diag.message_detail}")
    if diag.message_hint:
        parts.append(f"HINT: {diag.message_hint}")
    return "\n".join(parts)


def safe_execute(
    sql: str,
    params: dict[str, Any] | None = None,
    *,
    engine: Engine | None = None,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    statement_timeout_ms: int = STATEMENT_TIMEOUT_MS,
) -> ExecResult:
    """Check, then run, one SELECT. Never raises for bad SQL or a database error.

    Raises db.ReadOnlyNotConfigured when DATABASE_URL_READONLY is missing,
    because that is a setup problem, not a problem with the query.
    """
    try:
        checked = validate_sql(sql)
    except SQLValidationError as e:
        return ExecResult(sql=sql, error=str(e), blocked=True)

    to_run = sql.strip().rstrip(";").strip() if params else checked
    if engine is None:
        from db import get_readonly_engine
        engine = get_readonly_engine()
    try:
        df, truncated = run_readonly_query(
            engine, to_run, params, statement_timeout_ms=statement_timeout_ms, max_rows=max_rows,
        )
    except SQLAlchemyError as e:
        return ExecResult(sql=to_run, error=db_error_text(e))
    return ExecResult(sql=to_run, df=df, truncated=truncated)
