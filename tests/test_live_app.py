"""Live and free: the app's pages load on Neon, and the daily counts and feedback work.
No question is asked, so no Claude call is made. Skipped unless MEDQUERY_LIVE=1."""
import os
import re
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text
from streamlit.testing.v1 import AppTest

import db
import queries
from agent import telemetry
from agent.claude import Ledger
from ui import browse, chat

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)
APP = Path(__file__).resolve().parents[1] / "src" / "app.py"


def _words(at: AppTest) -> str:
    """Everything a page says: titles, headings, text, captions, buttons, tiles and the diagram."""
    words = [e.value for kind in (at.title, at.header, at.subheader, at.markdown, at.caption) for e in kind]
    words += [b.label for b in at.button] + [m.label for m in at.metric] + [e.label for e in at.expander]
    return "\n".join(words + [h.proto.body for h in at.get("html")])


def _no_old_page_names(at: AppTest) -> bool:
    """MedQuery isn't called a project anywhere, and no page is called App."""
    return not re.search(r"(?i)\bproject\b", _words(at)) and not re.search(r"\bApp\b", _words(at))


def test_sign_in_then_every_page_loads():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    assert [t.value for t in at.title] == ["MedQuery"]
    assert {"Sign in with Google", "Continue as guest"} <= {b.label for b in at.button}
    assert any("A Claude agent built with LangGraph" in m.value for m in at.markdown)     # leads with the agent
    assert not any("no AI is called" in m.value for m in at.markdown)
    assert any("this demo doesn't call the Claude API" in c.value for c in at.caption)    # the demo, as a note
    assert {"**Overview**", "**Explore**", "**Results**"} <= {m.value.split("] ")[-1] for m in at.markdown}
    assert _no_old_page_names(at)

    at.button(key="enter_guest").click().run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Overview"]  # the first page after sign-in
    diagram = " ".join(h.proto.body for h in at.get("html"))
    assert all(part in diagram for part in ("PubMed", "Streamlit UI", "Browse", "Template router", "Supervisor",
                                            "SQL writer", "Claude API", "Spend ledger", "Telemetry", "Results page"))
    assert "Free answers" not in diagram                     # the original architecture; the demo is a note
    assert {"Route to a template", "Supervisor", "Clarify"} <= {b.label for b in at.button}   # the agent's steps
    at.button(key="flow_agent_question_clarify").click().run()   # clicking a step shows what it does
    assert any("which Wang?" in m.value for m in at.markdown)
    assert any("this demo doesn't call the Claude API" in m.value for m in at.markdown)      # the note
    at.button(key="flow_free_question_check").click().run()     # the demo's own path, inside the note
    assert any("would look right and be wrong" in m.value for m in at.markdown)
    assert at.metric[0].label == "Articles" and at.metric[0].value != "n/a"

    assert at.button(key="next_1").label == "Next: Explore"
    at.button(key="next_1").click().run()
    assert [t.value for t in at.title] == ["Explore"]

    for page, title in (("views/explore.py", "Explore"), ("views/results.py", "Results"),
                        ("views/overview.py", "Overview")):
        at.switch_page(page).run()
        assert not at.exception, page
        assert [t.value for t in at.title] == [title]
        assert _no_old_page_names(at), page


def test_leaving_returns_to_the_sign_in_page():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.button(key="enter_guest").click().run()
    at.button(key="chip_leave").click().run()
    assert not at.exception
    assert [t.value for t in at.title] == ["MedQuery"]


def _guest_on_the_explore_page() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.button(key="enter_guest").click().run()
    return at.switch_page("views/explore.py").run()


def test_ask_mode_shows_the_examples_and_an_open_input():
    at = _guest_on_the_explore_page()
    assert not at.exception
    assert {b.label for b in at.button} >= set(chat.EXAMPLES)
    assert not at.chat_input[0].proto.disabled


def test_a_question_gets_a_free_answer_card(monkeypatch):
    from agent import claude
    monkeypatch.setattr(claude.Claude, "ask", lambda *a, **k: pytest.fail("the app called Claude"))
    at = _guest_on_the_explore_page()
    at.chat_input[0].set_value("How many reviews about melanoma since 2020?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Tested template" in text and "No AI" in text and "reviews mainly about Melanoma" in text
    assert [t.label for t in at.tabs] == ["Table", "SQL", "How it was matched"]
    at.chat_input[0].set_value("hi how are you doing today").run()
    assert any("No AI is called" in m.value for m in at.markdown)


def test_browse_mode_filters_by_kind_and_opens_a_pmid():
    at = _guest_on_the_explore_page()
    at.session_state["app_mode"] = browse.MODE
    at.run()
    assert not at.exception
    at.selectbox(key="browse_kind").select("review").run()
    assert set(at.dataframe[0].value["kind"]) == {"Review"}
    at.text_input(key="browse_lookup").input("43106763").run()
    assert any("Rational design of mRNA delivery" in m.value for m in at.markdown)


def test_the_results_page_draws_its_numbers():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.button(key="enter_guest").click().run()
    at.switch_page("views/results.py").run()
    assert not at.exception
    assert len(at.get("vega_lite_chart")) == 3         # cost, time, and spend by purpose
    assert at.metric[0].label == "Best score" and at.metric[0].value.endswith("/20")
    assert any("What we learned" in h.value for h in at.header)


def test_spend_by_purpose_adds_up_to_the_total():
    ledger = Ledger()
    by_purpose = ledger.by_purpose()
    assert list(by_purpose.values()) == sorted(by_purpose.values(), reverse=True)
    assert sum(by_purpose.values()) == pytest.approx(ledger.spent())


def test_search_counts_and_article_details_on_neon():
    engine = db.get_engine()
    reviews = queries.search_articles(engine, "pembrolizumab", 2018, 2027, None, 500, kind="review")
    assert len(reviews) and set(reviews["kind"]) == {"review"}
    assert queries.count_articles(engine, "pembrolizumab", 2018, 2027, None, kind="review") == len(reviews)
    article = queries.get_article_detail(engine, 43106763)
    assert article["kind"] == "review" and article["doi"] and article["pmc_id"].startswith("PMC")
    assert article["keywords"] and article["main_topics"]
    assert set(article["main_topics"]) <= set(article["mesh_terms"])


def test_daily_counts_and_feedback_on_neon():
    key = f"guest:pytest{uuid.uuid4().hex[:10]}"
    before_guests = telemetry.guest_questions_today()
    ids = [telemetry.record({"user_id": key, "question": f"pytest {i}", "route": "template", "ok": True})
           for i in range(2)]
    try:
        assert telemetry.questions_today(key) == 2
        assert telemetry.guest_questions_today() == before_guests + 2
        telemetry.set_feedback(ids[0], -1, "the count looked wrong")
        with db.get_engine().connect() as c:
            row = c.execute(text("SELECT feedback, feedback_note FROM agent.telemetry WHERE id = :i"),
                            {"i": ids[0]}).one()
        assert tuple(row) == (-1, "the count looked wrong")
    finally:
        with db.get_engine().begin() as c:
            c.execute(text("DELETE FROM agent.telemetry WHERE id = ANY(:ids)"), {"ids": ids})
