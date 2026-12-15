"""SQL safety check for every query the Q&A and the agent run.

validate_sql() parses the SQL with sqlglot (PostgreSQL dialect) and allows only
one read-only query over the 6 PubMed tables:

1. It must parse, and be exactly one statement.
2. That statement must be a query (SELECT, WITH ... SELECT, UNION ...).
3. Every part of a WITH must itself be a query.
4. Every table it reads, in every scope, must be one of the 6 PubMed tables.
   A WITH name counts only where PostgreSQL can see it, and names are compared
   the way PostgreSQL compares them (unquoted names are lowercased).
5. No SELECT INTO, FOR UPDATE/SHARE, or data- or schema-changing parts.
6. No risky functions: settings, sequences, functions that run SQL given as
   text, the *_to_xml exporters, and anything starting pg_, lo_, dblink, txid_,
   brin_ or gin_. A function call may name no schema other than public.
7. No SQL comments.

It returns the SQL regenerated from the checked parse tree, which is what gets
run. The database is the real wall (a user that can read only those 6 tables,
a read-only transaction, a 5-second limit); this check gives fast, clear
feedback before anything reaches it.
"""
from __future__ import annotations

import logging
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import traverse_scope

logging.getLogger("sqlglot").setLevel(logging.ERROR)

ALLOWED_TABLES = frozenset({
    "journals", "authors", "mesh_terms", "articles", "article_authors", "article_mesh",
})
ALLOWED_SCHEMAS = frozenset({"", "public"})
MAX_SQL_CHARS = 20_000

_FORBIDDEN_NODES = tuple(getattr(exp, name) for name in (
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable",
    "Command", "Set", "Transaction", "Commit", "Rollback", "Grant", "Revoke", "Copy",
    "Use", "Analyze", "Refresh", "Into", "Lock",
) if hasattr(exp, name))
_FORBIDDEN_FUNCTIONS = frozenset({
    "set_config", "current_setting", "set_limit", "setseed",   # server settings
    "nextval", "setval", "currval", "lastval",                   # sequences
    "ts_stat", "ts_rewrite", "crosstab", "connectby",            # run SQL given as text
    "lo_import", "lo_export", "dblink",                          # files, other databases
})
_FORBIDDEN_PREFIXES = ("pg_", "lo_", "dblink", "txid_", "brin_", "gin_")
_PLAIN_NAME = re.compile(r"[a-z_][a-z0-9_]*")
_CALL_NAME = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_CODE_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class SQLValidationError(ValueError):
    """Raised when SQL fails a safety check; the message says which one."""


def extract_sql(text: str) -> str:
    """Pull SQL out of a markdown code fence if present, else return trimmed text."""
    m = _CODE_FENCE.search(text)
    candidate = m.group(1) if m else text
    return candidate.strip().rstrip(";").strip()


def validate_sql(sql: str) -> str:
    """Raise SQLValidationError if the SQL is unsafe; otherwise return it regenerated from the parse tree."""
    try:
        return _validate(sql)
    except SQLValidationError:
        raise
    except Exception as e:  # a bug in the checker must never let SQL through
        raise SQLValidationError(f"The SQL could not be checked ({type(e).__name__}).") from None


def _validate(sql: str) -> str:
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise SQLValidationError("Empty SQL.")
    if len(text) > MAX_SQL_CHARS:
        raise SQLValidationError(f"The SQL is longer than {MAX_SQL_CHARS:,} characters.")
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except SqlglotError as e:
        raise SQLValidationError(f"Could not parse the SQL: {str(e).splitlines()[0]}") from None
    if len(statements) != 1:
        raise SQLValidationError("Exactly one statement is allowed.")
    # Compare names the way PostgreSQL does: unquoted names fold to lowercase.
    tree = normalize_identifiers(statements[0], dialect="postgres")

    if not isinstance(tree, exp.Query):
        first = text.split(None, 1)[0].upper()
        raise SQLValidationError(f"Only SELECT queries are allowed (this one starts with {first}).")
    if any(node.comments for node in tree.find_all(exp.Expression)):
        raise SQLValidationError("SQL comments are not allowed.")

    bad = next(tree.find_all(*_FORBIDDEN_NODES), None)
    if isinstance(bad, exp.Into):
        raise SQLValidationError("SELECT INTO isn't allowed.")
    if isinstance(bad, exp.Lock):
        raise SQLValidationError("FOR UPDATE or FOR SHARE isn't allowed.")
    if bad is not None:
        raise SQLValidationError(f"{bad.key.upper()} isn't allowed inside a query.")

    for cte in tree.find_all(exp.CTE):
        if not isinstance(cte.this, exp.Query):
            raise SQLValidationError("Every part of a WITH must be a SELECT.")
    for node in tree.find_all(exp.Column, exp.Table):
        ident = node.this
        if isinstance(ident, exp.Identifier) and not ident.quoted and ident.name == "table":
            raise SQLValidationError("TABLE name isn't supported. Write SELECT * FROM name instead.")

    for func in tree.find_all(exp.Func):
        _check_function(func)
    for dot in tree.find_all(exp.Dot):
        if isinstance(dot.expression, exp.Func):
            schema = dot.this.name if isinstance(dot.this, exp.Identifier) else None
            if schema != "public":
                raise SQLValidationError(f"Function calls can't name the schema {dot.this.sql()}.")

    # Tables, scope by scope: a WITH name only covers the scopes that can see it.
    try:
        scopes = list(traverse_scope(tree))
    except SqlglotError:
        raise SQLValidationError("Could not work out which tables the SQL reads.") from None
    for scope in scopes:
        for table in scope.tables:
            if _is_cte_reference(table, scope.cte_sources):
                continue
            _check_table(table)

    # A second pass over the whole tree, for any table a scope did not list.
    cte_names = {cte.alias for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if _is_cte_reference(table, cte_names):
            continue
        _check_table(table)

    try:
        return tree.sql(dialect="postgres", unsupported_level=ErrorLevel.RAISE)
    except SqlglotError:
        raise SQLValidationError("The SQL uses something the checker can't reproduce exactly.") from None


def _is_cte_reference(table: exp.Table, cte_names) -> bool:
    return not table.db and not table.catalog and bool(table.name) and table.name in cte_names


def _check_table(table: exp.Table) -> None:
    if table.catalog or table.db not in ALLOWED_SCHEMAS:
        raise SQLValidationError(f"Only the 6 PubMed tables can be read (not {_shown(table)}).")
    if isinstance(table.this, exp.Func):
        return  # a function used as a table, such as generate_series(); checked with the other functions
    if not isinstance(table.this, exp.Identifier) or table.name not in ALLOWED_TABLES:
        raise SQLValidationError(f"Only the 6 PubMed tables can be read (not {_shown(table)}).")


def _shown(table: exp.Table) -> str:
    name = table.name or (table.this.sql(dialect="postgres") if table.this else "?")
    return ".".join(part for part in (table.catalog, table.db, name) if part)


def _function_names(func: exp.Func) -> set[str]:
    """The names a call goes by: as written, as sqlglot knows it, and as PostgreSQL will see it."""
    if isinstance(func, exp.Anonymous):
        this = func.this
        return {(this.name if isinstance(this, exp.Identifier) else str(this)).lower()}
    names = {func.sql_name().lower()}
    m = _CALL_NAME.match(func.sql(dialect="postgres"))
    if m:
        names.add(m.group(1).lower())
    return names


def _check_function(func: exp.Func) -> None:
    for name in _function_names(func):
        if not _PLAIN_NAME.fullmatch(name):
            raise SQLValidationError(f"The function name {name!r} isn't allowed.")
        if name in _FORBIDDEN_FUNCTIONS or "_to_xml" in name or name.startswith(_FORBIDDEN_PREFIXES):
            raise SQLValidationError(f"The function {name}() isn't allowed.")
