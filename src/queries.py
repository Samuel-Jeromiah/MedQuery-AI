"""Parameterized SQL helpers for the Streamlit UI."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import Engine, text


# ---------------------------------------------------------- filter facets --
def list_journals(engine: Engine) -> list[str]:
    sql = text("SELECT name FROM journals ORDER BY name")
    with engine.connect() as c:
        return [r[0] for r in c.execute(sql)]


def year_bounds(engine: Engine) -> tuple[int, int]:
    sql = text("SELECT MIN(year), MAX(year) FROM articles WHERE year IS NOT NULL")
    with engine.connect() as c:
        lo, hi = c.execute(sql).one()
    return int(lo or 2000), int(hi or 2026)


# ----------------------------------------------------------------- search --
KINDS = ("research", "review", "editorial", "correction")   # articles.kind, from PubMed's publication types


def _search_filter(keyword: str | None, year_from: int | None, year_to: int | None,
                   journals: list[str] | None, kind: str | None) -> tuple[str, dict[str, Any]]:
    """The WHERE clause and its parameters, shared by search_articles and count_articles."""
    where: list[str] = []
    params: dict[str, Any] = {}
    if keyword:
        where.append("(a.title ILIKE :kw OR a.abstract ILIKE :kw)")
        params["kw"] = f"%{keyword}%"
    if year_from is not None:
        where.append("a.year >= :yf")
        params["yf"] = year_from
    if year_to is not None:
        where.append("a.year <= :yt")
        params["yt"] = year_to
    if journals:
        where.append("j.name = ANY(:journals)")
        params["journals"] = list(journals)
    if kind and kind != "any":
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, or 'any'")
        where.append("a.kind = :kind")
        params["kind"] = kind
    return ("WHERE " + " AND ".join(where) if where else ""), params


def search_articles(
    engine: Engine,
    keyword: str | None,
    year_from: int | None,
    year_to: int | None,
    journals: list[str] | None,
    limit: int = 200,
    kind: str | None = None,
) -> pd.DataFrame:
    """Search articles with optional filters: summary rows, newest first."""
    where_sql, params = _search_filter(keyword, year_from, year_to, journals, kind)
    sql = text(f"""
        SELECT
            a.pmid,
            a.title,
            a.year,
            j.name AS journal,
            a.kind,
            (SELECT COUNT(*) FROM article_authors aa WHERE aa.article_id = a.pmid) AS n_authors,
            (SELECT COUNT(*) FROM article_mesh am WHERE am.article_id = a.pmid) AS n_mesh
        FROM articles a
        LEFT JOIN journals j ON a.journal_id = j.id
        {where_sql}
        ORDER BY a.year DESC NULLS LAST, a.pmid DESC
        LIMIT :limit
    """)
    return pd.read_sql(sql, engine, params={**params, "limit": limit})


def count_articles(
    engine: Engine,
    keyword: str | None,
    year_from: int | None,
    year_to: int | None,
    journals: list[str] | None,
    kind: str | None = None,
) -> int:
    """How many articles match the same filters as search_articles, without a limit."""
    where_sql, params = _search_filter(keyword, year_from, year_to, journals, kind)
    sql = text(f"SELECT COUNT(*) FROM articles a LEFT JOIN journals j ON a.journal_id = j.id {where_sql}")
    with engine.connect() as c:
        return int(c.execute(sql, params).scalar_one())


# ----------------------------------------------------------------- detail --
def get_article_detail(engine: Engine, pmid: int) -> dict | None:
    """One article: its fields, authors in order, all MeSH terms, and the main topics among them."""
    sql = text("""
        SELECT a.pmid, a.title, a.abstract, a.year, j.name AS journal,
               a.kind, a.pub_types, a.doi, a.pmc_id, a.keywords
        FROM articles a
        LEFT JOIN journals j ON a.journal_id = j.id
        WHERE a.pmid = :pmid
    """)
    authors_sql = text("""
        SELECT au.full_name
        FROM article_authors aa
        JOIN authors au ON au.id = aa.author_id
        WHERE aa.article_id = :pmid
        ORDER BY aa.position
    """)
    mesh_sql = text("""
        SELECT mt.term, am.is_major
        FROM article_mesh am
        JOIN mesh_terms mt ON mt.id = am.mesh_id
        WHERE am.article_id = :pmid
        ORDER BY mt.term
    """)
    with engine.connect() as c:
        row = c.execute(sql, {"pmid": pmid}).mappings().fetchone()
        if not row:
            return None
        authors = [r[0] for r in c.execute(authors_sql, {"pmid": pmid})]
        mesh = c.execute(mesh_sql, {"pmid": pmid}).all()
    article = dict(row)
    article["pub_types"] = list(article["pub_types"] or [])
    article["keywords"] = list(article["keywords"] or [])
    return {**article, "authors": authors, "mesh_terms": [t for t, _ in mesh],
            "main_topics": [t for t, major in mesh if major]}


# ---------------------------------------------------------- LLM Q&A path --
def run_readonly_query(
    engine: Engine,
    sql: str,
    params: dict[str, Any] | None = None,
    *,
    statement_timeout_ms: int = 5000,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Run one already-checked SELECT in a read-only transaction with a time limit.

    Call it through safe_sql.safe_execute(), which checks the SQL first.
    Returns (rows, truncated). With max_rows, only max_rows + 1 rows are fetched,
    in one go from a server-side cursor, and truncated says whether there were more.
    Without params the SQL goes to the driver as it is, so a ':' or '%' inside a
    string stays text. With params it goes through text(), which binds :name.
    """
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be at least 1, or None for all rows")
    with engine.connect() as c:
        c.exec_driver_sql("SET TRANSACTION READ ONLY")
        c.exec_driver_sql(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}")
        options: dict[str, Any] = {"yield_per": max_rows + 1} if max_rows else {"stream_results": True}
        if params:
            result = c.execute(text(sql), params, execution_options=options)
        else:
            result = c.exec_driver_sql(sql, execution_options={**options, "no_parameters": True})
        try:
            columns = list(result.keys())
            rows = result.fetchmany(max_rows + 1) if max_rows else result.fetchall()
        finally:
            result.close()
    truncated = max_rows is not None and len(rows) > max_rows
    records = [tuple(r) for r in (rows[:max_rows] if truncated else rows)]
    return pd.DataFrame.from_records(records, columns=columns, coerce_float=True), truncated
