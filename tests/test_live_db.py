"""Live checks against the real database, as the read-only user medquery_ro.

Skipped unless MEDQUERY_LIVE=1:

    MEDQUERY_LIVE=1 pytest tests/test_live_db.py -v

The "raw" tests send SQL straight to the database, skipping the SQL check, to
prove the database itself is the wall. The others go through safe_execute(),
the way the app and the agent run SQL.
"""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

import db
from safe_sql import db_error_text, safe_execute
from test_sql_guard import ALLOWED

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)
RAW = {"no_parameters": True}


@pytest.fixture(scope="module")
def ro():
    engine = create_engine(db.readonly_url(), pool_pre_ping=True)
    yield engine
    engine.dispose()


def raw_error(engine, *statements: str) -> str:
    """Run statements straight on the read-only connection; return the database's error."""
    with engine.connect() as c:
        try:
            for sql in statements:
                result = c.exec_driver_sql(sql, execution_options=RAW)
                if result.returns_rows:
                    result.fetchall()
        except SQLAlchemyError as e:
            return db_error_text(e)
    pytest.fail(f"the database allowed: {statements[-1]}")


# ------------------------------------------------- the database is the wall --
def test_queries_run_as_the_readonly_user():
    res = safe_execute("SELECT current_user AS u")
    assert res.ok, res.error
    assert res.df["u"][0] == "medquery_ro"


def test_the_pubmed_tables_are_readable():
    res = safe_execute("SELECT COUNT(*) AS n FROM articles")
    assert res.ok, res.error
    assert res.df["n"][0] > 0


@pytest.mark.parametrize("sql", [
    "SELECT * FROM agent.telemetry",
    "SELECT * FROM agent.spend_ledger",
])
def test_raw_agent_schema_is_off_limits(ro, sql):
    assert "permission denied for schema agent" in raw_error(ro, sql)


def test_raw_etl_runs_is_off_limits(ro):
    assert "permission denied for table etl_runs" in raw_error(ro, "SELECT * FROM etl_runs")


@pytest.mark.parametrize("sql", [
    "INSERT INTO journals (name) VALUES ('x')",
    "UPDATE articles SET title = title WHERE pmid = 0",
    "DELETE FROM article_mesh WHERE article_id = 0",
    "CREATE TABLE public.x (i int)",
    "DROP TABLE articles",
])
def test_raw_writes_fail(ro, sql):
    err = raw_error(ro, sql)
    assert "read-only transaction" in err or "permission denied" in err or "must be owner" in err, err


def test_raw_writes_fail_even_with_read_only_turned_off(ro):
    err = raw_error(ro, "SET TRANSACTION READ WRITE", "INSERT INTO journals (name) VALUES ('x')")
    assert "permission denied for table journals" in err


def test_raw_sequences_cant_move(ro):
    with db.get_engine().connect() as c:
        seq = c.execute(text("SELECT pg_get_serial_sequence('journals', 'id')")).scalar()
    if not seq:
        pytest.skip("journals.id has no sequence")
    err = raw_error(ro, f"SELECT nextval('{seq}')")
    assert "permission denied for sequence" in err or "read-only transaction" in err, err


def test_raw_statement_limit_is_5_seconds(ro):
    assert "statement timeout" in raw_error(ro, "SELECT pg_sleep(6)")


# ------------------------------------------------------ through safe_execute --
def test_heavy_allowed_query_is_stopped_after_5_seconds():
    res = safe_execute("SELECT COUNT(*) FROM articles a CROSS JOIN articles b CROSS JOIN journals j")
    assert not res.blocked
    assert "statement timeout" in res.error


def test_database_error_comes_back_with_its_hint():
    res = safe_execute("SELECT titel FROM articles")
    assert not res.blocked
    assert 'column "titel" does not exist' in res.error
    assert "HINT: Perhaps you meant" in res.error


def test_percent_and_colon_inside_strings_stay_text():
    res = safe_execute("SELECT COUNT(*) AS n FROM articles WHERE title ILIKE '%1:2%' OR title ILIKE '%cancer%'")
    assert res.ok, res.error
    assert res.df["n"][0] > 0


def test_only_max_rows_come_back():
    res = safe_execute("SELECT pmid FROM articles ORDER BY pmid", max_rows=10)
    assert res.ok, res.error
    assert len(res.df) == 10 and res.truncated
    assert res.df["pmid"].is_monotonic_increasing


def test_template_with_values():
    res = safe_execute(
        "SELECT COUNT(*) AS n FROM articles WHERE year BETWEEN :y1 AND :y2 AND title ILIKE '%' || :kw || '%'",
        {"y1": 2015, "y2": 2025, "kw": "vaccine"},
    )
    assert res.ok, res.error
    assert res.df["n"][0] > 0


@pytest.mark.parametrize("sql", ALLOWED.values(), ids=ALLOWED.keys())
def test_regenerated_sql_runs_on_postgres(sql):
    res = safe_execute(sql, max_rows=5)
    assert res.ok, f"{res.error}\n{res.sql}"
