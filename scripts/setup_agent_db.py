"""Create the agent schema and the read-only database user. Safe to run again.

    python scripts/setup_agent_db.py

1. Runs sql/agent_schema.sql as the owner (DATABASE_URL): the `agent` schema,
   which only the owner can use, and its tables.
2. Creates the login role medquery_ro, or gives it a new password if it exists:
   at most 5 connections, read-only transactions by default, a 5-second limit
   per statement, and SELECT on the 6 PubMed tables only. It gets nothing in
   the agent schema and no access to etl_runs.
3. Writes DATABASE_URL_READONLY into .env. The password is random and is never printed.
4. Connects once as medquery_ro to confirm it works.

Restart the app afterwards so it picks up the new URL.
"""
from __future__ import annotations

import os
import re
import secrets
import sys
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
SCHEMA_FILE = ROOT / "sql" / "agent_schema.sql"
ROLE = "medquery_ro"
PUBMED_TABLES = ("journals", "authors", "mesh_terms", "articles", "article_authors", "article_mesh")
RAW = {"no_parameters": True}  # send the SQL to the driver as it is


def sql_statements(path: Path) -> list[str]:
    """Split a .sql file on ';', dropping full-line comments. The file keeps ';' out of strings."""
    lines = path.read_text(encoding="utf-8").splitlines()
    body = "\n".join(line for line in lines if not line.strip().startswith("--"))
    return [s.strip() for s in body.split(";") if s.strip()]


def set_env_value(path: Path, key: str, value: str) -> None:
    """Set KEY=value in a .env file, keeping every other line and the line endings as they are."""
    content = path.read_text(encoding="utf-8", newline="") if path.exists() else ""
    line = f"{key}={value}"
    pattern = re.compile(rf"^{re.escape(key)}=[^\r\n]*", re.MULTILINE)
    if pattern.search(content):
        content = pattern.sub(lambda _: line, content)
    else:
        newline = "\r\n" if "\r\n" in content else "\n"
        if content and not content.endswith(("\n", "\r")):
            content += newline
        content += line + newline
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="")
    os.replace(tmp, path)


def reason(exc: BaseException) -> str:
    """PostgreSQL's message only. SQLAlchemy's own text repeats the SQL, which holds the password."""
    diag = getattr(getattr(exc, "orig", None), "diag", None)
    return getattr(diag, "message_primary", None) or type(exc).__name__


def main() -> int:
    owner_url = (dotenv_values(ENV_FILE).get("DATABASE_URL") or "").strip()
    if not owner_url:
        print("Set DATABASE_URL in .env first.")
        return 1
    password = secrets.token_urlsafe(24)   # letters, digits, - and _ only: safe inside quotes
    owner = create_engine(owner_url)
    step = "connect as the owner"
    try:
        with owner.begin() as c:
            step = "run sql/agent_schema.sql"
            for statement in sql_statements(SCHEMA_FILE):
                c.exec_driver_sql(statement, execution_options=RAW)

            step = f"create {ROLE}"
            exists = c.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": ROLE}).first()
            verb = "ALTER" if exists else "CREATE"
            c.exec_driver_sql(
                f"{verb} ROLE {ROLE} WITH LOGIN CONNECTION LIMIT 5 PASSWORD '{password}'",
                execution_options=RAW,
            )

            step = f"set up {ROLE}'s limits and grants"
            database = c.dialect.identifier_preparer.quote(c.execute(text("SELECT current_database()")).scalar_one())
            for statement in (
                f"ALTER ROLE {ROLE} SET default_transaction_read_only = on",
                f"ALTER ROLE {ROLE} SET statement_timeout = '5s'",
                f"GRANT CONNECT ON DATABASE {database} TO {ROLE}",
                f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {ROLE}",
                f"REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {ROLE}",
                f"REVOKE ALL ON SCHEMA agent FROM {ROLE}",
                f"GRANT USAGE ON SCHEMA public TO {ROLE}",
                f"GRANT SELECT ON {', '.join(PUBMED_TABLES)} TO {ROLE}",
            ):
                c.exec_driver_sql(statement, execution_options=RAW)
    except SQLAlchemyError as e:
        print(f"[ERROR] could not {step}: {reason(e)}")
        return 1
    finally:
        owner.dispose()
    print(f"[OK] schema `agent` ready, and {ROLE} {'given a new password' if exists else 'created'}")

    ro_url = make_url(owner_url).set(username=ROLE, password=password).render_as_string(hide_password=False)
    set_env_value(ENV_FILE, "DATABASE_URL_READONLY", ro_url)
    print("[OK] DATABASE_URL_READONLY written to .env (the password is not shown)")

    ro = create_engine(ro_url)
    try:
        with ro.connect() as c:
            user, read_only, limit, articles = c.execute(text(
                "SELECT current_user, current_setting('default_transaction_read_only'),"
                " current_setting('statement_timeout'), (SELECT COUNT(*) FROM articles)"
            )).one()
    except SQLAlchemyError as e:
        print(f"[ERROR] could not connect as {ROLE}: {reason(e)}")
        return 1
    finally:
        ro.dispose()
    print(f"[OK] connected as {user}: read-only by default = {read_only}, "
          f"statement limit = {limit}, articles it can read = {articles:,}")
    print("Restart the app so it uses the new read-only connection.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
