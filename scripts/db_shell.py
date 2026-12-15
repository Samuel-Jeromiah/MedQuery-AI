"""Open an interactive SQL shell (pgcli) on the database in .env. Read-only by default.

Usage:
    python scripts/db_shell.py           # look around; changes are blocked
    python scripts/db_shell.py --write   # allow changes (careful)

Inside the shell:  \\dt lists the tables,  \\d articles shows a table's columns,
SELECT ... runs a query,  \\q quits.
Needs the dev tools:  pip install -r requirements-dev.txt
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def libpq_env(url: str) -> dict[str, str]:
    """Turn a Postgres URL into libpq's PG* variables, so the password never appears on screen."""
    parts = urlsplit(url.replace("postgresql+psycopg://", "postgresql://", 1))
    query = {key: values[-1] for key, values in parse_qs(parts.query).items()}
    env = {
        "PGHOST": parts.hostname or "",
        "PGPORT": str(parts.port or 5432),
        "PGUSER": unquote(parts.username or ""),
        "PGPASSWORD": unquote(parts.password or ""),
        "PGDATABASE": unquote(parts.path.lstrip("/")),
        "PGSSLMODE": query.get("sslmode", ""),
        "PGCHANNELBINDING": query.get("channel_binding", ""),
    }
    return {key: value for key, value in env.items() if value}


def main() -> int:
    url = (dotenv_values(ROOT / ".env").get("DATABASE_URL") or "").strip()
    if not url:
        print("Set DATABASE_URL in .env first.")
        return 2
    env = {**os.environ, **libpq_env(url)}
    args = sys.argv[1:]
    if "--write" in args:
        args.remove("--write")
        print("Changes are allowed in this session.")
    else:
        env["PGOPTIONS"] = "-c default_transaction_read_only=on"
        print("Read-only session: changes are blocked. Use --write to allow them.")
    return subprocess.call([sys.executable, "-m", "pgcli", *args], env=env)


if __name__ == "__main__":
    sys.exit(main())
