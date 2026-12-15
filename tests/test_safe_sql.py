"""Offline tests for src/safe_sql.py and the read-only engine's fail-closed rule."""
import pytest

import db
from safe_sql import db_error_text, safe_execute


class NoEngine:
    """Fails the test if anything tries to reach the database."""

    def connect(self):
        raise AssertionError("blocked SQL must never reach the database")


def test_blocked_sql_never_reaches_the_database():
    res = safe_execute("DELETE FROM articles", engine=NoEngine())
    assert res.blocked and not res.ok
    assert "Only SELECT" in res.error
    assert res.df is None


def test_blocked_template_never_reaches_the_database():
    res = safe_execute("SELECT * FROM agent.telemetry WHERE user_id = :u", {"u": "x"}, engine=NoEngine())
    assert res.blocked
    assert "6 PubMed tables" in res.error


def test_db_error_text_keeps_postgres_message_and_hint():
    class Diag:
        message_primary = 'column "titel" does not exist'
        message_detail = None
        message_hint = 'Perhaps you meant to reference the column "articles.title".'

    class Orig(Exception):
        diag = Diag()

    class Wrapped(Exception):
        orig = Orig("ignored")

    assert db_error_text(Wrapped()) == (
        'column "titel" does not exist\n'
        'HINT: Perhaps you meant to reference the column "articles.title".'
    )


def test_db_error_text_without_diag():
    assert db_error_text(RuntimeError("boom\nsecond line")) == "boom"


def test_readonly_url_fails_closed(monkeypatch):
    monkeypatch.delenv("DATABASE_URL_READONLY", raising=False)
    monkeypatch.delenv("MEDQUERY_MODE", raising=False)
    with pytest.raises(db.ReadOnlyNotConfigured):
        db.readonly_url()


def test_readonly_url_pipeline_mode_may_use_owner(monkeypatch):
    monkeypatch.delenv("DATABASE_URL_READONLY", raising=False)
    monkeypatch.setenv("MEDQUERY_MODE", "pipeline")
    monkeypatch.setenv("DATABASE_URL", "postgresql://owner@host/db")
    assert db.readonly_url() == "postgresql://owner@host/db"


def test_readonly_url_prefers_the_readonly_user(monkeypatch):
    monkeypatch.setenv("DATABASE_URL_READONLY", "postgresql://medquery_ro@host/db")
    monkeypatch.setenv("MEDQUERY_MODE", "pipeline")
    assert db.readonly_url() == "postgresql://medquery_ro@host/db"
