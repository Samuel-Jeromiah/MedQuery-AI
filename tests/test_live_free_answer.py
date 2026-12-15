"""Live and free: free answers on the real database and the real search by meaning.

The promise checked here: when the rules answer, the answer is right. On the gold set, every
answer given must match the gold rows; the rest must be refused, never guessed.
Skipped unless MEDQUERY_LIVE=1 (and after `python scripts/load_knowledge.py`)."""
import os

import pytest
from sqlalchemy import text

import db
import free_answer as fa
from agent import memory
from agent.examples import EXAMPLES
from agent.templates import TEMPLATES
from evals.gold_set import GOLD_SET
from evals.scoring import score
from safe_sql import safe_execute

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)


@pytest.fixture(scope="module")
def ask():
    store = memory.get_store()
    with db.get_engine().connect() as c:
        mesh = [r[0] for r in c.execute(text("SELECT term FROM mesh_terms"))]
        journals = [r[0] for r in c.execute(text("SELECT name FROM journals"))]
    known = fa.knowledge(mesh, journals)
    return lambda q: fa.answer(q, store=store, known=known, run=safe_execute)


def test_every_template_phrasing_is_answered_by_its_template(ask):
    for template in TEMPLATES:
        for phrasing in template.phrasings:
            a = ask(phrasing)
            assert (a.kind, a.matched) == ("template", template.id), phrasing
            assert a.rows is not None


def test_every_solved_question_gets_an_answer(ask):
    for example in EXAMPLES:
        a = ask(example.question)
        assert a.kind in ("template", "example") and a.rows is not None, example.question


def test_on_the_gold_set_every_answer_given_is_right(ask):
    answered = 0
    for g in GOLD_SET:
        a = ask(g.question)
        if a.kind not in ("template", "example"):
            continue
        answered += 1
        gold = safe_execute(g.sql)
        right, why = score({"columns": list(gold.df.columns), "rows": gold.df.astype(object).values.tolist()},
                           {"columns": a.columns, "rows": a.rows})
        assert right, f"{g.id} answered wrongly ({why}) by {a.matched}"
    assert answered >= 8                  # 8 of 20 when this was written; the rest are refused
