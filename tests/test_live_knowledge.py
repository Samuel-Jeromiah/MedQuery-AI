"""Live checks: the agent's knowledge matches the real database, and every query in it runs.

Skipped unless MEDQUERY_LIVE=1:

    MEDQUERY_LIVE=1 pytest tests/test_live_knowledge.py -v
"""
import os
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, text

import db
from agent.catalog import CLINICAL_TRIAL_TYPES, DRUGS_NOT_IN_MESH, GLOSSARY, TABLES
from agent.examples import EXAMPLES
from agent.templates import BY_ID, TEMPLATES
from evals.gold_set import GOLD_SET
from safe_sql import safe_execute

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)


@pytest.fixture(scope="module")
def ro():
    engine = create_engine(db.readonly_url(), pool_pre_ping=True)
    yield engine
    engine.dispose()


def column_values(engine, sql: str, **params) -> list:
    with engine.connect() as c:
        return [row[0] for row in c.execute(text(sql), params)]


def rows(df) -> list[tuple]:
    """A result as sorted rows, with numbers rounded, so two results can be compared."""
    def norm(v):
        return round(float(v), 4) if isinstance(v, (float, Decimal)) else v
    return sorted(tuple(norm(v) for v in r) for r in df.itertuples(index=False, name=None))


# ------------------------------------------------- the catalog is accurate --
def test_catalog_columns_and_types_match_the_database(ro):
    with ro.connect() as c:
        actual = set(c.execute(text("""
            SELECT cl.relname, att.attname, format_type(att.atttypid, att.atttypmod)
            FROM pg_attribute att
            JOIN pg_class cl ON cl.oid = att.attrelid
            JOIN pg_namespace ns ON ns.oid = cl.relnamespace
            WHERE ns.nspname = 'public' AND cl.relname = ANY(:tables)
              AND att.attnum > 0 AND NOT att.attisdropped"""), {"tables": list(TABLES)}).all())
    expected = {(t.name, col.name, col.type) for t in TABLES.values() for col in t.columns}
    assert actual == expected


@pytest.mark.parametrize("table, column, value", [
    (t.name, col.name, v) for t in TABLES.values() for col in t.columns for v in col.examples
])
def test_catalog_sample_values_exist(ro, table, column, value):
    is_array = TABLES[table].columns[[c.name for c in TABLES[table].columns].index(column)].type.endswith("[]")
    where = f":v = ANY({column})" if is_array else f"{column} = :v"
    assert column_values(ro, f"SELECT 1 FROM {table} WHERE {where} LIMIT 1", v=value), value


def test_glossary_terms_are_real_mesh_terms(ro):
    wanted = {m for s in GLOSSARY for m in s.mesh}
    found = set(column_values(ro, "SELECT term FROM mesh_terms WHERE term = ANY(:t)", t=sorted(wanted)))
    assert wanted - found == set()


def test_drugs_said_not_to_be_mesh_terms_are_not(ro):
    assert column_values(ro, "SELECT term FROM mesh_terms WHERE lower(term) = ANY(:d)",
                         d=list(DRUGS_NOT_IN_MESH)) == []


def test_every_trial_type_in_the_data_is_sorted(ro):
    present = set(column_values(
        ro, "SELECT DISTINCT t FROM articles, unnest(pub_types) AS t WHERE t ILIKE '%trial%'"))
    assert present - set(CLINICAL_TRIAL_TYPES) <= {"Clinical Trial Protocol", "Clinical Trial, Veterinary"}


# ----------------------------------------------------- every query runs --
@pytest.mark.parametrize("t", TEMPLATES, ids=lambda t: t.id)
def test_template_runs_and_finds_rows(t):
    res = safe_execute(t.sql, t.sample_values())
    assert res.ok, f"{res.error}\n{t.sql}"
    assert len(res.df) > 0


@pytest.mark.parametrize("ex", EXAMPLES, ids=lambda e: e.question[:40])
def test_example_runs_and_finds_something(ex):
    res = safe_execute(ex.sql, max_rows=50)
    assert res.ok, f"{res.error}\n{res.sql}"
    assert len(res.df) > 0
    assert not (res.df.shape == (1, 1) and not res.df.iloc[0, 0]), "the example's answer is 0 or empty"


@pytest.mark.parametrize("g", GOLD_SET, ids=lambda g: g.id)
def test_gold_answer_runs_and_is_stable(g):
    first = safe_execute(g.sql, max_rows=100)
    assert first.ok, f"{first.error}\n{first.sql}"
    assert len(first.df) > 0 and first.df.iloc[0, 0] is not None
    assert not first.truncated
    second = safe_execute(g.sql, max_rows=100)
    assert rows(second.df) == rows(first.df)


@pytest.mark.parametrize("g", [g for g in GOLD_SET if g.template], ids=lambda g: g.id)
def test_template_gives_the_gold_answer(g):
    template = BY_ID[g.template]
    got = safe_execute(template.sql, template.bind(g.template_values))
    want = safe_execute(g.sql)
    assert got.ok and want.ok, got.error or want.error
    assert rows(got.df) == rows(want.df)
