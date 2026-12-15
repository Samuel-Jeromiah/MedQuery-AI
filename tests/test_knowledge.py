"""Offline checks on the agent's knowledge (src/agent) and the gold set (evals)."""
import re
from collections import Counter

import pytest

from agent.catalog import GLOSSARY, RULES, TABLES, render_rules, render_schema, table_summaries
from agent.examples import EXAMPLES
from agent.templates import BY_ID, TEMPLATES
from evals.gold_set import GOLD_SET
from sql_guard import ALLOWED_TABLES, validate_sql

_STOP = set("""a an and are as at be by did do does each for from had has have how in is it its many
of on or the their there to was were what which with""".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def similarity(a: str, b: str) -> float:
    """Share of content words two questions have in common (Jaccard)."""
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb)


# ------------------------------------------------------------------ catalog --
def test_catalog_covers_exactly_the_6_tables():
    assert set(TABLES) == ALLOWED_TABLES


def test_schema_shows_meanings_and_hides_loader_columns():
    schema = render_schema()
    assert "pmid bigint: PubMed ID" in schema
    assert "'B7-H1 Antigen'" in schema
    assert "record_hash" not in schema and "created_at" not in schema


def test_schema_for_chosen_tables_only():
    schema = render_schema(["journals"])
    assert schema.startswith("journals:") and "articles:" not in schema
    with pytest.raises(KeyError):
        render_schema(["etl_runs"])


def test_rules_and_glossary():
    text = render_rules()
    assert len(RULES) >= 10 and len(GLOSSARY) >= 20
    assert "- PD-L1: 'B7-H1 Antigen'" in text  # everyday word -> exact MeSH name
    assert len(table_summaries().splitlines()) == 6


# ---------------------------------------------------------------- templates --
def test_template_count_and_ids():
    assert 10 <= len(TEMPLATES) <= 15
    assert len(BY_ID) == len(TEMPLATES)
    assert {t.family for t in TEMPLATES} == {"count", "per_year", "list", "ranking", "breakdown", "details"}


@pytest.mark.parametrize("t", TEMPLATES, ids=lambda t: t.id)
def test_template_is_well_formed(t):
    assert t.placeholders == {p.name for p in t.params}, "every blank in the SQL is declared, and only those"
    assert len(t.phrasings) >= 3
    assert all(p.sample is not None for p in t.params if p.required), "required blanks have a test value"
    validate_sql(t.sql)
    t.sample_values()


def test_bind_fills_in_defaults():
    assert BY_ID["count_articles"].bind({}) == {"kind": "any", "year_from": 1900, "year_to": 2100}
    assert BY_ID["top_journals"].bind({"limit": 5})["limit"] == 5


def test_bind_accepts_a_number_written_as_text():
    assert BY_ID["article_details"].bind({"pmid": "30833750"}) == {"pmid": 30833750}


@pytest.mark.parametrize("template_id, values, message", [
    ("topic_count", {}, "term is required"),
    ("count_articles", {"kind": "reviews"}, "one of"),
    ("count_articles", {"year_from": 2030, "year_to": 2020}, "after"),
    ("count_articles", {"year_from": 1500}, "from 1900"),
    ("top_journals", {"limit": 500}, "from 1 to 100"),
    ("top_journals", {"limit": True}, "whole number"),
    ("count_articles", {"colour": "red"}, "unknown"),
    ("mention_count", {"words": "x" * 300}, "1 to 200"),
])
def test_bind_refuses_bad_values(template_id, values, message):
    with pytest.raises(ValueError, match=message):
        BY_ID[template_id].bind(values)


# ----------------------------------------------------------------- examples --
def test_example_count_and_unique_questions():
    assert 25 <= len(EXAMPLES) <= 35
    assert len({e.question for e in EXAMPLES}) == len(EXAMPLES)


@pytest.mark.parametrize("ex", EXAMPLES, ids=lambda e: e.question[:40])
def test_example_sql_passes_the_guard(ex):
    validate_sql(ex.sql)


# ----------------------------------------------------------------- gold set --
def test_gold_set_shape():
    assert len(GOLD_SET) == 20
    assert len({g.id for g in GOLD_SET}) == 20
    assert Counter(g.difficulty for g in GOLD_SET) == {"easy": 6, "medium": 8, "hard": 6}


@pytest.mark.parametrize("g", GOLD_SET, ids=lambda g: g.id)
def test_gold_sql_passes_the_guard(g):
    validate_sql(g.sql)
    if g.template:
        BY_ID[g.template].bind(g.template_values)


# ----------------------------------------------- no leaks into the agent --
def test_no_example_is_a_near_copy_of_a_gold_question():
    score, example, gold = max((similarity(e.question, g.question), e.question, g.question)
                               for e in EXAMPLES for g in GOLD_SET)
    assert score < 0.5, f"{example!r} is too close to {gold!r} ({score:.2f})"


def test_no_example_sql_is_a_gold_answer():
    gold_sql = {re.sub(r"\s+", " ", g.sql).strip().lower() for g in GOLD_SET}
    assert not [e for e in EXAMPLES if re.sub(r"\s+", " ", e.sql).strip().lower() in gold_sql]


def test_template_phrasings_do_not_copy_gold_questions():
    score, phrasing, gold = max((similarity(p, g.question), p, g.question)
                                for t in TEMPLATES for p in t.phrasings for g in GOLD_SET)
    assert score < 0.75, f"{phrasing!r} is too close to {gold!r} ({score:.2f})"
