"""Offline tests for evals/report.py's numbers, which both summary.md and the app's Results page use."""
import pytest

from evals import report


def row(qid, *, right=True, difficulty="easy", cost=0.001, seconds=2.0, calls=1, **extra):
    return {"qid": qid, "right": right, "difficulty": difficulty, "cost_usd": cost, "seconds": seconds,
            "llm_calls": calls, **extra}


@pytest.fixture
def latest():
    """Two questions: Haiku one-pass misses the hard one, Haiku's agent gets both."""
    return {
        ("haiku", "one_pass", None, "Q1"): row("Q1", cost=0.001, seconds=1.0),
        ("haiku", "one_pass", None, "Q2"): row("Q2", right=False, difficulty="hard", cost=0.003, seconds=3.0),
        ("haiku", "agent", None, "Q1"): row("Q1", cost=0.004, seconds=8.0, calls=3, route="template",
                                             template_expected="mention_count", template_used="mention_count"),
        ("haiku", "agent", None, "Q2"): row("Q2", difficulty="hard", cost=0.006, seconds=12.0, calls=5,
                                             route="agent", template_expected=None, sql_tries=2, clarified=True),
    }


def test_each_setup_is_summed_per_level(latest):
    one_pass, agent = report.setups(latest, n=2)
    assert (one_pass["mode_name"], one_pass["right"]) == ("one-pass", 1)
    assert one_pass["by_level"] == {"easy": (1, 1), "medium": (0, 0), "hard": (0, 1)}
    assert one_pass["cost"] == pytest.approx(0.002) and one_pass["seconds"] == 2.0 and one_pass["calls"] == 1
    assert agent["right"] == 2 and agent["model_name"] == "Haiku 5.5"


def test_a_setup_missing_answers_is_left_out(latest):
    del latest[("haiku", "agent", None, "Q2")]
    assert [s["mode"] for s in report.setups(latest, n=2)] == ["one_pass"]


def test_how_the_agent_answered(latest):
    (haiku,) = report.routes(latest, n=2)
    assert (haiku["template"], haiku["expected_used"], haiku["expected"]) == (1, 1, 1)
    assert (haiku["unexpected"], haiku["sql_runs"], haiku["clarified"]) == (0, 2, 1)


def test_the_ladder_keeps_only_complete_steps(latest):
    latest[("haiku", "ladder", "schema_only", "Q1")] = row("Q1", cost=0.001)
    latest[("haiku", "ladder", "schema_only", "Q2")] = row("Q2", right=False, cost=0.002)
    latest[("haiku", "ladder", "rules", "Q1")] = row("Q1")          # one answer short: left out
    steps = report.ladder(latest, n=2)
    assert [(s["what"], s["right"]) for s in steps] == [("the schema only", 1), ("+ the 5 closest examples instead "
                                                                                 "(one-pass)", 1),
                                                         ("the full agent: templates, supervisor, 12 tools", 2)]
    assert steps[0]["cost"] == pytest.approx(0.003)


def test_question_by_question_marks_each_complete_setup():
    first, second = report.GOLD_SET[0].id, report.GOLD_SET[1].id
    latest = {("sonnet", "one_pass", None, first): row(first),
              ("sonnet", "one_pass", None, second): row(second, right=False),
              ("sonnet", "agent", None, first): row(first)}            # one answer short: not a column
    complete, questions = report.grid(latest, n=2)
    assert [label for label, _, _ in complete] == ["S-1pass"]
    marks = {q["id"]: q["right"] for q in questions}
    assert len(marks) == len(report.GOLD_SET)
    assert (marks[first], marks[second]) == ([True], [False])


def test_answers_cost(latest):
    assert report.answers_cost(latest) == pytest.approx(0.014)


def test_summary_md_is_what_the_results_files_say():
    """summary.md is rendered from the same numbers as the Results page, so they can't disagree."""
    latest, first_router = report.load()
    expected = (report.RESULTS / "summary.md").read_text(encoding="utf-8")
    assert report.render(latest, first_router, report.router_dev()) == expected
