"""Offline tests for Phase 3's building blocks: the Claude connection, the memory and the 12 tools.
A fake Claude and an in-memory store stand in for the real ones, so these cost nothing."""
import json

import pandas as pd
import pytest
from langgraph.store.memory import InMemoryStore

from agent import claude as claude_mod
from agent import memory, tools
from agent.claude import BudgetExceeded, Claude, attempts_from, cost_usd
from fakes import FakeAnthropic, FakeLedger, json_reply, message, text, tool_call, word_embed
from safe_sql import ExecResult

OPUS, SONNET, HAIKU = "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"


def make_claude(*replies, main=OPUS, spent=0.0):
    return Claude(client=FakeAnthropic(*replies), ledger=FakeLedger(spent), main=main, effort="low")


@pytest.fixture
def store():
    s = InMemoryStore(index={"dims": 64, "embed": word_embed, "fields": ["text"]})
    memory.load_knowledge(s)
    return s


# ------------------------------------------------------------------- prices --
def test_prices_per_million_tokens():
    m = 1_000_000
    assert cost_usd(OPUS, input_tokens=m) == pytest.approx(4.00)
    assert cost_usd(OPUS, output_tokens=m) == pytest.approx(20.00)
    assert cost_usd(OPUS, cache_read=m) == pytest.approx(0.20)          # 0.05x
    assert cost_usd(OPUS, cache_write_5m=m) == pytest.approx(5.00)      # 1.25x
    assert cost_usd(SONNET, input_tokens=m, output_tokens=m) == pytest.approx(12.00)
    assert cost_usd(HAIKU, input_tokens=m // 20, output_tokens=m) == pytest.approx(0.005 + 0.50)
    assert cost_usd(HAIKU, input_tokens=200_000) == pytest.approx(0.10)  # over 100K: $0.50 per million
    assert cost_usd("claude-made-up", input_tokens=m) == pytest.approx(10.00)  # unlisted: priced high


def test_each_fallback_attempt_is_priced_at_its_own_model():
    body = {"model": OPUS, "betas": ["x"]}
    resp = message(body, content=[{"type": "text", "text": "ok"}], usage={"iterations": [
        {"type": "message", "model": OPUS, "input_tokens": 1000, "output_tokens": 0,
         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
        {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1000, "output_tokens": 100,
         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}]})
    attempts = attempts_from(resp.usage, resp.model)
    assert [a.model for a in attempts] == [OPUS, "claude-opus-4-8"]
    assert attempts[1].cost_usd == pytest.approx((1000 * 5 + 100 * 25) / 1e6)


# ------------------------------------------------------------- requests --
def test_main_call_on_opus_sets_effort_caching_and_fallbacks():
    body = make_claude().request(role="main", system="Stable instructions", messages=[{"role": "user", "content": "q"}])
    assert body["model"] == OPUS
    assert body["output_config"] == {"effort": "low"}
    assert "thinking" not in body                                   # always on for Opus 5.5
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["betas"] == ["server-side-fallback-2026-07-01"] and body["fallbacks"] == "default"
    assert body["max_tokens"] >= 8000                               # room for thinking plus the reply


def test_small_steps_use_haiku_with_thinking_off_and_no_fallback():
    body = make_claude().request(role="small", system="s", messages=[{"role": "user", "content": "q"}])
    assert body["model"] == HAIKU
    assert body["thinking"] == {"type": "disabled"}
    assert "fallbacks" not in body and "betas" not in body          # Haiku 5.5 has no server-side fallback


def test_haiku_as_the_main_model_thinks_and_has_no_fallback():
    body = make_claude(main=HAIKU).request(role="main", system="s", messages=[{"role": "user", "content": "q"}])
    assert body["model"] == HAIKU and "thinking" not in body and "fallbacks" not in body


def test_schema_and_conversation_caching_are_opt_in():
    c = make_claude()
    plain = c.request(role="main", system="s", messages=[{"role": "user", "content": "q"}])
    assert "format" not in plain["output_config"] and "cache_control" not in plain
    body = c.request(role="main", system="s", messages=[{"role": "user", "content": "q"}],
                     schema=tools.SQL_SCHEMA, cache_conversation=True)
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": tools.SQL_SCHEMA}
    assert body["cache_control"] == {"type": "ephemeral"}


# ------------------------------------------------------------------- ask --
def test_ask_parses_json_and_records_the_cost():
    c = make_claude(json_reply({"sql": "SELECT 1", "assumptions": ""}, usage={"input_tokens": 500, "output_tokens": 80}))
    reply = c.ask(role="main", system="s", messages=[{"role": "user", "content": "q"}], schema=tools.SQL_SCHEMA)
    assert reply.data == {"sql": "SELECT 1", "assumptions": ""}
    assert c.ledger.rows[0]["model"] == OPUS
    assert c.ledger.rows[0]["cost_usd"] == pytest.approx((500 * 4 + 80 * 20) / 1e6)
    assert reply.cost_usd == pytest.approx(c.ledger.rows[0]["cost_usd"])


def test_refusal_is_a_reply_not_a_crash():
    c = make_claude(text("", stop_reason="refusal", stop_details={"type": "refusal", "category": "bio"}))
    reply = c.ask(role="main", system="s", messages=[{"role": "user", "content": "q"}], schema=tools.SQL_SCHEMA)
    assert reply.refused and reply.refusal_category == "bio" and reply.data is None
    assert len(c.ledger.rows) == 1                                  # still recorded


def test_budget_stop_happens_before_the_call(monkeypatch):
    monkeypatch.setenv("CLAUDE_BUDGET_USD", "5")
    c = make_claude(json_reply({"sql": "SELECT 1", "assumptions": ""}), spent=4.95)
    with pytest.raises(BudgetExceeded):
        c.ask(role="main", system="s" * 4000, messages=[{"role": "user", "content": "q"}])
    assert c.client.requests == []                                  # nothing was sent


def test_reply_keeps_thinking_blocks_for_replay():
    c = make_claude(tool_call("execute_sql", {"sql": "SELECT 1"}))
    reply = c.ask(role="main", system="s", messages=[{"role": "user", "content": "q"}], tools=tools.definitions())
    assert [b["type"] for b in reply.content] == ["thinking", "tool_use"]
    assert reply.content[0]["signature"] == "sig-1"
    assert [(c["name"], c["input"]) for c in reply.tool_calls] == [("execute_sql", {"sql": "SELECT 1"})]


# ------------------------------------------------------------- the tools --
def _walk(schema):
    yield schema
    for v in schema.values():
        if isinstance(v, dict):
            yield from _walk(v)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    yield from _walk(x)


def test_twelve_strict_tools_in_a_fixed_order():
    defs = tools.definitions()
    assert len(defs) == 12
    assert [d["name"] for d in defs] == sorted(d["name"] for d in defs)
    assert json.dumps(defs, sort_keys=True) == json.dumps(tools.definitions(), sort_keys=True)
    for d in defs:
        schema = d["input_schema"]
        assert d["strict"] is True and schema["required"] == list(schema["properties"])
        for node in _walk(schema):
            assert not {"minimum", "maximum", "minLength", "maxLength", "pattern"} & set(node)
            if node.get("type") == "object":
                assert node["additionalProperties"] is False


def test_knowledge_loads_and_reloads_cleanly(store):
    counts = memory.load_knowledge(store)
    assert counts == {"template phrasings": 60, "examples": 31}
    store.put(memory.EXAMPLES_NS, "stale", {"text": "an old example", "sql": "SELECT 1"})
    memory.load_knowledge(store)
    assert store.get(memory.EXAMPLES_NS, "stale") is None


def test_find_templates_gives_one_entry_per_template(store):
    found = memory.find_templates(store, "How many articles mention pembrolizumab", k=3)
    assert found[0]["template"] == "mention_count"
    assert len({f["template"] for f in found}) == len(found) >= 3


def test_shortlist_adds_the_rest_of_the_top_hits_family():
    scored = [{"template": "articles_per_year", "score": 0.83}, {"template": "articles_by_kind", "score": 0.75},
              {"template": "count_articles", "score": 0.74}, {"template": "topic_per_year", "score": 0.72},
              {"template": "mention_count", "score": 0.71}]
    assert [h["template"] for h in memory.shortlist(scored)] == [
        "articles_per_year", "articles_by_kind", "count_articles", "topic_per_year"]


def test_preferences_use_a_fixed_list_of_keys(store):
    assert memory.save_preference(store, "u1", "year_range", " 2015 - 2025 ") == "2015-2025"
    assert memory.get_profile(store, "u1") == {"year_range": "2015-2025"}
    with pytest.raises(ValueError):
        memory.save_preference(store, "u1", "favourite_colour", "blue")
    with pytest.raises(ValueError):
        memory.save_preference(store, "u1", "row_limit", "1000")
    assert memory.remove_preference(store, "u1", "year_range") is True
    assert memory.get_profile(store, "u1") == {}


def test_past_queries_are_per_user(store):
    memory.remember_query(store, "alice@example.com", question="reviews about melanoma", sql="SELECT 1",
                          answer="12", ok=True)
    assert memory.past_queries(store, "alice@example.com", "melanoma reviews")[0]["answer"] == "12"
    assert memory.past_queries(store, "bob@example.com", "melanoma reviews") == []
    assert all("alice" not in "/".join(ns) for ns in store.list_namespaces())  # ids are hashed


def test_generate_sql_sends_examples_and_question(store):
    ctx = tools.ToolContext(claude=make_claude(json_reply({"sql": "SELECT COUNT(*) FROM articles;", "assumptions": ""})),
                            store=store)
    out, is_error = tools.run_tool(ctx, "generate_sql", {"question": "How many articles mention nivolumab?",
                                                         "tables": None, "base_sql": None, "failed_sql": None,
                                                         "error": None})
    assert not is_error and json.loads(out)["sql"] == "SELECT COUNT(*) FROM articles"
    sent = ctx.claude.client.requests[0]
    assert sent["system"][0]["text"] == tools.sql_writer_system()
    user = sent["messages"][0]["content"]
    assert user.count("Q: ") == 5 and user.endswith("Question: How many articles mention nivolumab?")


def test_retry_sends_the_question_the_failed_sql_and_the_error(store):
    ctx = tools.ToolContext(claude=make_claude(json_reply({"sql": "SELECT title FROM articles", "assumptions": ""})),
                            store=store)
    tools.run_tool(ctx, "generate_sql", {"question": "Show titles", "tables": None, "base_sql": None,
                                         "failed_sql": "SELECT titel FROM articles",
                                         "error": 'column "titel" does not exist'})
    user = ctx.claude.client.requests[0]["messages"][0]["content"]
    assert "Similar solved questions" not in user
    assert user == ('Question: Show titles\n\nThis SQL failed:\nSELECT titel FROM articles\n\n'
                    'Database error:\ncolumn "titel" does not exist\n\nTry again.')


def test_sql_writer_instructions_are_stable_and_long_enough_to_cache():
    assert tools.sql_writer_system() == tools.sql_writer_system()
    assert len(tools.sql_writer_system()) > 4 * 512                  # well over the 512-token minimum
    assert "Rules" not in tools.sql_writer_system(rules=False)


def test_execute_sql_shows_10_rows_and_allows_3_runs(store, monkeypatch):
    df = pd.DataFrame({"year": range(2000, 2025), "n": range(25)})
    monkeypatch.setattr(tools, "safe_execute", lambda sql, engine=None: ExecResult(sql=sql, df=df))
    ctx = tools.ToolContext(claude=make_claude(), store=store)
    for left in (2, 1, 0):
        out = json.loads(tools.run_tool(ctx, "execute_sql", {"sql": "SELECT 1"})[0])
        assert out["ok"] and out["tries_left"] == left and out["row_count"] == 25 and len(out["first_rows"]) == 10
    out = json.loads(tools.run_tool(ctx, "execute_sql", {"sql": "SELECT 1"})[0])
    assert not out["ok"] and "No tries left" in out["error"]


def test_execute_sql_passes_back_the_database_error(store, monkeypatch):
    monkeypatch.setattr(tools, "safe_execute", lambda sql, engine=None: ExecResult(
        sql=sql, error='column "titel" does not exist\nHINT: Perhaps you meant ...'))
    out = json.loads(tools.run_tool(tools.ToolContext(claude=make_claude(), store=store),
                                    "execute_sql", {"sql": "SELECT titel FROM articles"})[0])
    assert out == {"ok": False, "tries_left": 2, "blocked_by_safety_check": False,
                   "error": 'column "titel" does not exist\nHINT: Perhaps you meant ...'}


def test_select_tables_and_explain_sql_use_haiku(store):
    c = make_claude(json_reply({"tables": ["mesh_terms", "articles", "article_mesh"]}), text("It counts articles."))
    ctx = tools.ToolContext(claude=c, store=store)
    out = json.loads(tools.run_tool(ctx, "select_tables", {"question": "articles about melanoma"})[0])
    assert out == {"tables": ["articles", "mesh_terms", "article_mesh"]}   # always in catalog order
    out = json.loads(tools.run_tool(ctx, "explain_sql", {"sql": "SELECT COUNT(*) FROM articles", "question": "q"})[0])
    assert out == {"explanation": "It counts articles."}
    assert [r["model"] for r in c.client.requests] == [HAIKU, HAIKU]


def test_ask_user_only_once_and_bad_input_is_an_error(store):
    ctx = tools.ToolContext(claude=make_claude(), store=store)
    first = json.loads(tools.run_tool(ctx, "ask_user", {"question": "Which years?", "options": None})[0])
    assert first["status"].startswith("Waiting") and ctx.pending_question["question"] == "Which years?"
    assert "already asked" in json.loads(tools.run_tool(ctx, "ask_user", {"question": "x", "options": None})[0])["error"]
    out, is_error = tools.run_tool(ctx, "save_preference", {"key": "row_limit", "value": "lots"})
    assert is_error and "row_limit" in json.loads(out)["error"]
    assert tools.run_tool(ctx, "no_such_tool", {})[1] is True
    assert [entry["tool"] for entry in ctx.log] == ["ask_user", "ask_user", "save_preference", "no_such_tool"]


def test_get_schema_and_find_template_are_free(store):
    ctx = tools.ToolContext(claude=make_claude(), store=store)
    schema = json.loads(tools.run_tool(ctx, "get_schema", {"tables": ["journals"]})[0])
    assert schema["schema"].startswith("journals:") and "B7-H1 Antigen" in schema["rules"]
    found = json.loads(tools.run_tool(ctx, "find_template", {"question": "Top 10 journals by number of papers"})[0])
    assert found["templates"][0]["template"] == "top_journals" and ":limit" in found["templates"][0]["sql"]
    assert ctx.claude.client.requests == []


def test_main_model_setting(monkeypatch):
    monkeypatch.setenv("MEDQUERY_MAIN_MODEL", "sonnet")
    assert claude_mod.main_model() == SONNET
    monkeypatch.setenv("MEDQUERY_MAIN_MODEL", "gpt")
    with pytest.raises(ValueError):
        claude_mod.main_model()
