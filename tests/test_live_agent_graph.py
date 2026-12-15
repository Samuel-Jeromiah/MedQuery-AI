"""Live and free: the real graph with the real Postgres checkpointer, store and database.
Only Claude is faked, so this checks that a turn's state saves, pauses, resumes and prunes on Neon.

Skipped unless MEDQUERY_LIVE=1 (and after `python scripts/load_knowledge.py`).
"""
import os
import uuid

import pytest
from sqlalchemy import text as sql_text

import db
from agent import memory, telemetry
from agent.claude import Claude
from agent.graph import AgentDeps, ask, build_graph
from fakes import FakeAnthropic, FakeLedger, json_reply, text, tool_call

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)
NONE_FITS = json_reply({"template": "none", "values": {}, "reason": "needs the agent"})


def checkpoints(thread: str) -> int:
    with db.get_engine().connect() as c:
        return c.execute(sql_text("SELECT COUNT(*) FROM agent.checkpoints WHERE thread_id = :t"), {"t": thread}).scalar()


@pytest.fixture
def thread_and_user():
    thread, user = f"pytest-{uuid.uuid4().hex[:8]}", f"pytest-{uuid.uuid4().hex[:8]}"
    yield thread, user
    memory.get_checkpointer().delete_thread(thread)
    memory.forget_user(memory.get_store(), user)


def deps(*replies) -> AgentDeps:
    claude = Claude(client=FakeAnthropic(*replies), ledger=FakeLedger(), main="claude-opus-5-5", effort="low")
    return AgentDeps(claude=claude, store=memory.get_store())


def test_a_template_turn_on_the_real_database(thread_and_user):
    thread, user = thread_and_user
    graph = build_graph(memory.get_checkpointer())
    out = ask(graph, deps(json_reply({"question_shape": "one number", "reason": "a mention count",
                                      "template": "mention_count",
                                      "values": {"words": "atezolizumab", "year_from": 2020}}),
                          json_reply({"answers_the_question": True, "answer": "134 articles."})),
              thread_id=thread, user_id=user, question="How many articles mention atezolizumab since 2020?")
    assert out.route == "template" and out.result["rows"] == [[134]]
    assert checkpoints(thread) == 1                                     # pruned to the latest


def test_a_clarifying_question_survives_in_postgres(thread_and_user):
    thread, user = thread_and_user
    graph = build_graph(memory.get_checkpointer())
    d = deps(NONE_FITS,
             tool_call("ask_user", {"question": "Which years do you mean?", "options": None}),
             tool_call("execute_sql", {"sql": "SELECT COUNT(*) AS n FROM articles WHERE year BETWEEN 2024 AND 2026"}),
             text("There are that many articles from 2024 to 2026."))
    first = ask(graph, d, thread_id=thread, user_id=user, question="How many recent articles are there?")
    assert first.status == "waiting" and checkpoints(thread) > 1        # nothing pruned while waiting
    second = ask(build_graph(memory.get_checkpointer()), d, thread_id=thread, user_id=user, clarification="2024 to 2026")
    assert second.status == "answered" and second.result["rows"][0][0] > 9000
    assert checkpoints(thread) == 1


def test_telemetry_rows_are_written():
    row_id = telemetry.record({"question": "pytest telemetry check", "route": "template", "ok": True, "cost_usd": 0})
    with db.get_engine().begin() as c:
        assert c.execute(sql_text("SELECT question FROM agent.telemetry WHERE id = :i"), {"i": row_id}).scalar() \
            == "pytest telemetry check"
        c.execute(sql_text("DELETE FROM agent.telemetry WHERE id = :i"), {"i": row_id})
