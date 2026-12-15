"""Offline tests for the agent graph: every path, with a fake Claude, an in-memory store and
checkpointer, and a fake database. Nothing here costs money or touches Neon."""
import json
import uuid

import pandas as pd
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agent import graph as agent_graph
from agent import memory, tools
from agent.claude import Claude
from agent.graph import SUPERVISOR_SYSTEM, AgentDeps, ask, build_graph
from fakes import FakeAnthropic, FakeLedger, json_reply, text, tool_call, word_embed
from safe_sql import ExecResult

OPUS, HAIKU = "claude-opus-5-5", "claude-haiku-5-5"
NONE_FITS = json_reply({"template": "none", "values": {}, "reason": "needs more than a template"})


class FakeDB:
    """Stands in for safe_execute. Agent SQL gets the queued results in order, then a default."""

    def __init__(self, *queued):
        self.queued = list(queued)
        self.runs: list[str] = []

    def __call__(self, sql, params=None, *, engine=None, max_rows=1000, statement_timeout_ms=5000):
        if "FROM mesh_terms WHERE term = :term" in sql:
            known = params["term"] in {"Melanoma", "Nanoparticles"}
            return ExecResult(sql=sql, df=pd.DataFrame({"one": [1] if known else []}))
        self.runs.append(sql)
        if self.queued:
            item = self.queued.pop(0)
            return item if isinstance(item, ExecResult) else ExecResult(sql=sql, df=item)
        return ExecResult(sql=sql, df=pd.DataFrame({"n": [42]}))


def failed(sql, error='column "titel" does not exist'):
    return ExecResult(sql=sql, error=error)


@pytest.fixture
def store():
    s = InMemoryStore(index={"dims": 64, "embed": word_embed, "fields": ["text"]})
    memory.load_knowledge(s)
    return s


@pytest.fixture
def run(store, monkeypatch):
    """run(*replies, db=FakeDB()) -> (ask_fn, claude, telemetry_rows, db)."""
    def make(*replies, db=None, spent=0.0, user="u1"):
        db = db or FakeDB()
        monkeypatch.setattr(agent_graph, "safe_execute", db)
        monkeypatch.setattr(tools, "safe_execute", db)
        claude = Claude(client=FakeAnthropic(*replies), ledger=FakeLedger(spent), main=OPUS, effort="low")
        rows: list[dict] = []
        deps = AgentDeps(claude=claude, store=store, telemetry=rows.append)
        g = build_graph(InMemorySaver())
        thread = uuid.uuid4().hex

        def ask_fn(question=None, clarification=None):
            return ask(g, deps, thread_id=thread, user_id=user, question=question, clarification=clarification)
        ask_fn.graph, ask_fn.thread = g, thread
        return ask_fn, claude, rows, db
    return make


def supervisor_requests(claude):
    return [r for r in claude.client.requests if r.get("system") == [
        {"type": "text", "text": SUPERVISOR_SYSTEM, "cache_control": {"type": "ephemeral"}}]]


# --------------------------------------------------------------- templates --
def test_a_fitting_template_answers_without_the_supervisor(run):
    ask_fn, claude, rows, db = run(
        json_reply({"question_shape": "one number", "reason": "a mention count with years",
                    "template": "mention_count", "values": {"words": "atezolizumab", "year_from": 2020}}),
        json_reply({"answers_the_question": True, "answer": "71 articles mention atezolizumab since 2020."}),
        db=FakeDB(pd.DataFrame({"articles": [71]})))
    out = ask_fn("How many articles mention atezolizumab since 2020?")
    assert out.status == "answered" and out.route == "template"
    assert out.answer == "71 articles mention atezolizumab since 2020."
    assert out.result["rows"] == [[71]] and "'atezolizumab'" in out.sql and "2020" in out.sql
    assert [r["model"] for r in claude.client.requests] == [HAIKU, HAIKU]   # fit check, then the wording
    wording = claude.client.requests[1]["messages"][0]["content"]
    assert 'Filters taken from the question: {"words": "atezolizumab", "year_from": 2020}' in wording
    assert "2100" not in wording                                            # no placeholder defaults
    assert not supervisor_requests(claude)
    assert rows[0]["route"] == "template" and rows[0]["ok"] is True and rows[0]["llm_calls"] == 2


def test_an_unknown_mesh_term_sends_the_question_to_the_agent(run):
    ask_fn, claude, _, _ = run(
        json_reply({"question_shape": "one number", "reason": "topic count", "template": "topic_count",
                    "values": {"term": "Melanomas"}}),
        text("I need to look this up differently."))
    out = ask_fn("How many articles are about melanomas?")
    assert out.route == "agent" and out.trace[0]["picked"] is None and "not a MeSH term" in out.trace[0]["reason"]
    assert len(supervisor_requests(claude)) == 1


def test_a_template_of_another_shape_is_refused(run):
    ask_fn, claude, _, db = run(
        json_reply({"question_shape": "one number", "reason": "reviews in a range of years",
                    "template": "articles_per_year", "values": {"kind": "review"}}),
        text("There were 2,022 reviews."))
    out = ask_fn("How many reviews came out from 2012 to 2016?")
    assert out.route == "agent" and out.trace[0]["picked"] is None
    assert out.trace[0]["reason"] == "the question wants one number, but articles_per_year returns one number per year"
    assert db.runs == []                                      # the template never ran


def test_a_template_result_that_misses_the_question_goes_to_the_agent(run):
    ask_fn, claude, rows, db = run(
        json_reply({"question_shape": "one number", "reason": "a mention count", "template": "mention_count",
                    "values": {"words": "nanobody"}}),
        json_reply({"answers_the_question": False, "answer": ""}),
        text("The agent's answer."),
        db=FakeDB(pd.DataFrame({"articles": [3]})))
    out = ask_fn("What share of papers mention nanobodies?")
    assert out.route == "agent" and out.answer == "The agent's answer."
    assert [s["step"] for s in out.trace][:2] == ["router", "template_mismatch"]
    assert len(db.runs) == 1 and len(supervisor_requests(claude)) == 1


def test_english_only_preference_skips_templates(run, store):
    memory.save_preference(store, "u1", "english_only", "yes")
    ask_fn, claude, _, _ = run(text("Answered by the agent."))
    out = ask_fn("How many reviews are there?")
    assert out.route == "agent" and len(claude.client.requests) == 1
    assert claude.client.requests[0]["messages"][-1]["content"].endswith("(My saved preferences: english_only=yes)")


# -------------------------------------------------------------- the agent --
def test_the_agent_writes_runs_and_answers(run):
    sql = "SELECT j.name, COUNT(*) AS n FROM articles a JOIN journals j ON j.id = a.journal_id GROUP BY j.name"
    ask_fn, claude, rows, db = run(
        NONE_FITS,
        tool_call("generate_sql", {"question": "Top 5 journals for gut microbiome articles since 2018",
                                   "tables": None, "base_sql": None, "failed_sql": None, "error": None}),
        json_reply({"sql": sql, "assumptions": "MeSH 'Gastrointestinal Microbiome'"}),
        tool_call("execute_sql", {"sql": sql}),
        text("Frontiers in immunology leads with 30 articles."),
        db=FakeDB(pd.DataFrame({"name": ["Frontiers in immunology"], "n": [30]})))
    out = ask_fn("Which 5 journals published the most articles mainly about the gut microbiome since 2018?")
    assert out.route == "agent" and out.answer == "Frontiers in immunology leads with 30 articles."
    assert out.sql == sql and out.result["rows"] == [["Frontiers in immunology", 30]]
    sup = supervisor_requests(claude)
    assert len(sup) == 3 and all(r["tools"] == tools.definitions() and r["cache_control"] for r in sup)
    # within the turn the conversation only grows: each request starts with the previous one's messages
    assert sup[1]["messages"][:len(sup[0]["messages"])] == sup[0]["messages"]
    assert [b["type"] for b in sup[1]["messages"][-2]["content"]] == ["thinking", "tool_use"]
    assert sup[1]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert rows[0]["route"] == "agent" and rows[0]["llm_calls"] == 5 and rows[0]["final_sql"] == sql


def test_a_failed_query_is_retried_the_articles_way(run):
    bad, good = "SELECT titel FROM articles", "SELECT title FROM articles LIMIT 5"
    ask_fn, claude, _, db = run(
        NONE_FITS,
        tool_call("execute_sql", {"sql": bad}),
        tool_call("generate_sql", {"question": "Show 5 titles", "tables": None, "base_sql": None,
                                   "failed_sql": bad, "error": 'column "titel" does not exist'}),
        json_reply({"sql": good, "assumptions": ""}),
        tool_call("execute_sql", {"sql": good}),
        text("Here are 5 titles."),
        db=FakeDB(failed(bad), pd.DataFrame({"title": ["a", "b", "c", "d", "e"]})))
    out = ask_fn("Show 5 titles")
    writer = [r for r in claude.client.requests if r["system"][0]["text"] == tools.sql_writer_system()][0]
    assert "This SQL failed:\nSELECT titel FROM articles" in writer["messages"][0]["content"]
    assert out.answer == "Here are 5 titles." and out.sql == good and db.runs == [bad, good]


def test_after_three_failed_runs_it_stops_and_explains(run):
    bad = "SELECT nope FROM articles"
    ask_fn, claude, rows, db = run(
        NONE_FITS,
        *[tool_call("execute_sql", {"sql": bad}) for _ in range(4)],
        text("I couldn't get a working query. The last SQL was SELECT nope FROM articles."),
        db=FakeDB(*[failed(bad, 'column "nope" does not exist')] * 3))
    out = ask_fn("Show the nope column")
    assert len(db.runs) == 3                                  # the 4th run was refused by the tool
    last_results = json.loads(supervisor_requests(claude)[-1]["messages"][-1]["content"][0]["content"])
    assert "No tries left" in last_results["error"]
    assert out.sql is None and rows[0]["ok"] is False and rows[0]["sql_tries"] == 3


def test_a_clarifying_question_pauses_the_turn_until_answered(run):
    ask_fn, claude, rows, _ = run(
        NONE_FITS,
        tool_call("ask_user", {"question": "Which years do you mean by recent?", "options": ["2024-2026", "2020-2026"]}),
        text("Here are the reviews from 2024 to 2026."))
    first = ask_fn("Show me recent reviews")
    assert first.status == "waiting" and first.answer == ""
    assert first.clarifying_question == {"question": "Which years do you mean by recent?",
                                         "options": ["2024-2026", "2020-2026"]}
    assert rows == []                                         # nothing is saved while waiting
    second = ask_fn(clarification="2024-2026")
    assert second.status == "answered" and second.answer == "Here are the reviews from 2024 to 2026."
    last = supervisor_requests(claude)[-1]["messages"]
    asked = [b for b in last[-2]["content"] if b["type"] == "tool_use"][0]
    assert last[-1]["content"] == [{"type": "tool_result", "tool_use_id": asked["id"],
                                    "content": json.dumps({"user_answer": "2024-2026"})}]
    assert len(rows) == 1


def test_the_supervisor_has_a_step_limit(run):
    ask_fn, claude, rows, _ = run(NONE_FITS, *[tool_call("get_profile", {}) for _ in range(6)])
    out = ask_fn("Keep looking things up")
    assert len(supervisor_requests(claude)) == 6
    assert out.route == "stopped" and out.answer.startswith("I ran out of steps")
    assert rows[0]["error"] == "step limit"


def test_a_refusal_gets_a_polite_answer(run):
    ask_fn, _, rows, _ = run(NONE_FITS, text("", stop_reason="refusal",
                                             stop_details={"type": "refusal", "category": "bio"}))
    out = ask_fn("A question the classifier declines")
    assert out.answer == "I can't help with that question." and rows[0]["ok"] is False


def test_the_budget_stop_answers_without_calling_claude(run, monkeypatch):
    monkeypatch.setenv("CLAUDE_BUDGET_USD", "5")
    ask_fn, claude, rows, _ = run(spent=4.9999)
    out = ask_fn("How many articles are there?")
    assert claude.client.requests == [] and "budget" in out.answer and rows[0]["error"] == "budget"


# ---------------------------------------------------------- conversation --
def test_follow_ups_see_earlier_turns_as_plain_text(run):
    sql = "SELECT COUNT(*) FROM articles"
    ask_fn, claude, _, _ = run(
        NONE_FITS, tool_call("execute_sql", {"sql": sql}), text("There are 42 articles."),
        NONE_FITS, text("Of those, 7 are reviews."))
    ask_fn("How many articles are there?")
    ask_fn("And how many of those are reviews?")
    messages = supervisor_requests(claude)[-1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"] == "How many articles are there?"
    assert isinstance(messages[1]["content"], str)            # no thinking blocks from the earlier turn
    assert "There are 42 articles." in messages[1]["content"] and f"SQL used:\n{sql}" in messages[1]["content"]
    assert "First rows:" in messages[1]["content"]
    fit = [r for r in claude.client.requests if r["model"] == HAIKU][-1]
    assert "Earlier question in this conversation: How many articles are there?" in fit["messages"][0]["content"]


def test_long_conversations_are_summarized_keeping_the_last_4_turns(run):
    ask_fn, claude, _, _ = run(NONE_FITS, text("Summary: 11 questions about counts."), text("Done."))
    ask_fn.graph.update_state({"configurable": {"thread_id": ask_fn.thread}}, {"user_id": "u1", "history": [
        {"question": f"question {i}", "answer": f"answer {i}", "sql": None, "preview": None} for i in range(11)]})
    ask_fn("question 11")
    messages = supervisor_requests(claude)[-1]["messages"]
    assert len(messages) == 4 * 2 + 1
    assert messages[0]["content"].startswith("(Summary of the conversation before this: Summary: 11 questions")
    assert messages[0]["content"].endswith("question 7")
    state = ask_fn.graph.get_state({"configurable": {"thread_id": ask_fn.thread}}).values
    assert len(state["history"]) == 5 and state["summary"].startswith("Summary: 11 questions")


def test_each_turn_is_remembered_for_the_user(run, store):
    ask_fn, _, rows, _ = run(NONE_FITS, text("It's 42."))
    ask_fn("How many articles mention nivolumab?")
    past = memory.past_queries(store, "u1", "nivolumab mentions")
    assert past[0]["question"] == "How many articles mention nivolumab?" and past[0]["answer"] == "It's 42."
    assert rows[0]["user_id"] != "u1" and len(rows[0]["user_id"]) == 24   # hashed, never the raw id
