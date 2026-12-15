"""Offline tests for the helpers in scripts/setup_agent_db.py."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("setup_agent_db", ROOT / "scripts" / "setup_agent_db.py")
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)


def test_set_env_value_replaces_only_that_line(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"A=1\r\nDATABASE_URL_READONLY=\r\n# note\r\nB=2\r\n")
    setup.set_env_value(env, "DATABASE_URL_READONLY", "postgresql://u:p@h/db?x=1&y=2")
    assert env.read_bytes() == (
        b"A=1\r\nDATABASE_URL_READONLY=postgresql://u:p@h/db?x=1&y=2\r\n# note\r\nB=2\r\n"
    )


def test_set_env_value_replaces_an_old_value(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"DATABASE_URL_READONLY=old\nB=2\n")
    setup.set_env_value(env, "DATABASE_URL_READONLY", "new")
    assert env.read_bytes() == b"DATABASE_URL_READONLY=new\nB=2\n"


def test_set_env_value_appends_when_missing(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"A=1")
    setup.set_env_value(env, "K", "v")
    assert env.read_bytes() == b"A=1\nK=v\n"


def test_agent_schema_splits_cleanly():
    statements = setup.sql_statements(ROOT / "sql" / "agent_schema.sql")
    assert statements[0] == "CREATE SCHEMA IF NOT EXISTS agent"
    assert statements[1] == "REVOKE ALL ON SCHEMA agent FROM PUBLIC"
    assert sum(s.startswith("CREATE TABLE") for s in statements) == 2
    assert all(s.startswith(("CREATE", "REVOKE", "COMMENT")) for s in statements)
