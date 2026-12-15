"""Live checks of the agent's memory on Neon. Free: no Claude calls, embeddings run locally.

Skipped unless MEDQUERY_LIVE=1, and they need `python scripts/load_knowledge.py` to have run.
The router check uses its own practice questions, never the gold set: tuning the router on
gold questions would spoil the Part 4 score.
"""
import os
import uuid
from typing import TypedDict

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

import db
from agent import memory
from evals.practice import PRACTICE

pytestmark = pytest.mark.skipif(
    os.getenv("MEDQUERY_LIVE") != "1", reason="set MEDQUERY_LIVE=1 to run the live database checks"
)

# The practice questions live in evals/practice.py, shared with evals/router_dev.py.


@pytest.fixture(scope="module")
def store():
    return memory.get_store()


def test_memory_tables_live_in_the_agent_schema_only():
    with db.get_engine().connect() as c:
        schemas = set(c.execute(text("""SELECT DISTINCT table_schema FROM information_schema.tables
            WHERE table_name IN ('store', 'store_vectors', 'checkpoints', 'checkpoint_writes')""")).scalars())
    assert schemas == {"agent"}


def test_the_readonly_user_cannot_read_the_memory():
    engine = create_engine(db.readonly_url())
    try:
        with engine.connect() as c, pytest.raises(SQLAlchemyError, match="permission denied for schema agent"):
            c.exec_driver_sql("SELECT * FROM agent.store LIMIT 1")
    finally:
        engine.dispose()


def test_knowledge_is_loaded(store):
    assert len(store.search(memory.TEMPLATES_NS, limit=1000)) == 60
    assert len(store.search(memory.EXAMPLES_NS, limit=1000)) == 31


def test_router_shortlists_the_right_template_for_new_questions(store):
    misses = {}
    for template_id, question in PRACTICE:
        shortlist = [h["template"] for h in memory.find_templates(store, question, k=3)]
        if template_id not in shortlist:
            misses[question] = shortlist
    assert not misses, misses


def test_store_search_is_exact():
    with db.get_engine().connect() as c:
        ann = c.execute(text("""SELECT COUNT(*) FROM pg_indexes WHERE schemaname = 'agent'
            AND tablename = 'store_vectors' AND indexdef ILIKE '%hnsw%'""")).scalar()
    assert ann == 0


def test_find_examples_returns_the_5_closest(store):
    found = memory.find_examples(store, "How many reviews about CAR-T cells came out each year?")
    assert len(found) == 5
    assert [f["score"] for f in found] == sorted((f["score"] for f in found), reverse=True)


def test_user_memory_round_trip(store):
    user = f"pytest-{uuid.uuid4().hex[:8]}@example.com"
    try:
        memory.remember_query(store, user, question="How many reviews about melanoma?", sql="SELECT 1",
                              answer="There are 120.", ok=True)
        assert memory.past_queries(store, user, "melanoma reviews")[0]["answer"] == "There are 120."
        memory.save_preference(store, user, "answer_style", "Brief")
        assert memory.get_profile(store, user) == {"answer_style": "brief"}
    finally:
        memory.forget_user(store, user)
    assert memory.get_profile(store, user) == {} and memory.past_queries(store, user, "melanoma") == []


def test_checkpoints_keep_a_thread_state():
    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        n: int

    graph = StateGraph(State)
    graph.add_node("add_one", lambda s: {"n": s["n"] + 1})
    graph.add_edge(START, "add_one")
    graph.add_edge("add_one", END)
    app = graph.compile(checkpointer=memory.get_checkpointer())
    thread = f"pytest-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread}}
    try:
        assert app.invoke({"n": 1}, config)["n"] == 2
        assert app.get_state(config).values == {"n": 2}
    finally:
        memory.get_checkpointer().delete_thread(thread)
    assert app.get_state(config).values == {}
