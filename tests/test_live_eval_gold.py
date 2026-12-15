"""Live and free: the scorer accepts every gold answer as itself, and each template that should
answer a gold question scores right. Skipped unless MEDQUERY_LIVE=1."""
import os

import pytest

from agent.templates import BY_ID
from evals.gold_set import GOLD_SET
from evals.scoring import score
from safe_sql import safe_execute

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)


def as_answer(res):
    return {"columns": list(res.df.columns), "rows": res.df.values.tolist()}


@pytest.mark.parametrize("g", GOLD_SET, ids=lambda g: g.id)
def test_gold_scores_right_against_itself(g):
    gold = as_answer(safe_execute(g.sql, max_rows=200))
    assert score(gold, gold) == (True, "same rows")


@pytest.mark.parametrize("g", [g for g in GOLD_SET if g.template], ids=lambda g: g.id)
def test_the_expected_template_scores_right(g):
    t = BY_ID[g.template]
    gold = as_answer(safe_execute(g.sql, max_rows=200))
    assert score(gold, as_answer(safe_execute(t.sql, t.bind(g.template_values))))[0]
