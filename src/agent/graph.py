"""The MedQuery agent: a LangGraph StateGraph over the Phase 3 building blocks.

    load_context -> route_template -> answer_template ---------------------> persist
                         |                  | (the template failed)            ^
                         v                  v                                  |
                    manage_context -> supervisor <-> tools -> clarify (waits)  |
                                          |____________________________________|

- load_context: starts a turn: the user's preferences, and the turn's counters set to zero.
- route_template: shortlists templates by meaning; Haiku checks for an exact fit and fills the
  blanks. answer_template runs it as the read-only user, and Haiku words the answer.
- manage_context: earlier turns as plain text (questions, answers, SQL; the last 2 with their
  first rows). Past 10 turns or about 12K tokens, Haiku summarizes all but the last 4.
- supervisor: the main model with the 12 tools. Within a turn its messages only grow, so its
  thinking blocks go back unchanged; earlier turns carry no thinking blocks at all.
- tools: runs the tool calls. (Our own node: LangGraph's ToolNode needs LangChain messages, and
  we call Claude through Anthropic's SDK.)
- clarify: ask_user's question. The graph pauses (interrupt) until the user answers.
- persist: the question and answer go into the user's memory and a telemetry row.

Limits per question: 6 supervisor calls, 3 SQL runs, one clarifying question and about 20K tokens
per request. ask() is the entry point: one question, or the answer to a clarifying question.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from agent import memory, router, tools
from agent.claude import BudgetExceeded, Claude
from agent.templates import BY_ID as TEMPLATES
from safe_sql import safe_execute

MAX_SUPERVISOR_CALLS = 6
MAX_REQUEST_TOKENS = 20_000
SUMMARIZE_AFTER_TURNS, SUMMARIZE_AFTER_TOKENS, KEEP_TURNS = 10, 12_000, 4
RESULT_ROWS_KEPT = 1000

SUPERVISOR_SYSTEM = """You are MedQuery, an assistant for questions about a database of about 27,600 PubMed articles on cancer immunotherapy, published from 1970 to 2027: titles, abstracts, years, journals, authors and their affiliations, MeSH topics, publication types and author keywords.

How to work
- A question about the data: call generate_sql with the complete question, then execute_sql with the SQL it returns, and answer from the rows.
- A follow-up ("only reviews", "and per year?"): call generate_sql with the complete question, combined with the earlier one, and pass the earlier answer's SQL as base_sql.
- If execute_sql fails, call generate_sql again with failed_sql and the error, then run the new SQL. After 3 runs, stop and explain what went wrong, showing the last SQL.
- 0 rows is not an error: check that the filters made sense, then say plainly that nothing matched.
- "What did I ask before?": search_past_queries. A standing preference ("from now on..."): save_preference, or remove_preference to drop one. The user's saved preferences come with each question; apply them unless the question says otherwise.
- Use ask_user only when a question is truly ambiguous and a guess would mislead, and at most once. Otherwise choose a reasonable reading and say what you assumed.
- Questions about this app, MeSH or what the data means: answer directly, with get_schema if it helps.

Answers
- Never state a number that didn't come from a query you ran for this question.
- Lead with the answer in one or two sentences. Name the main assumption (such as the MeSH term used) and any caveat that changes the reading, such as topic counts leaving out articles without MeSH terms (about a fifth of every year's articles, not only recent ones).
- Don't paste the SQL or the rows: the app shows them."""

SUMMARY_SYSTEM = ("Summarize an earlier part of a conversation with a PubMed database assistant in a few short "
                  "lines: the questions asked, the answers given, and any choices the user made. Keep numbers "
                  "and MeSH terms exactly as written.")


class TurnState(TypedDict, total=False):
    # kept across turns (the checkpointer saves them per thread)
    user_id: str
    history: list[dict]          # earlier turns: question, answer, sql, preview
    summary: str                 # what happened before the turns kept in history
    # this turn
    question: str
    profile: dict
    route: str                   # template, agent or stopped
    template: dict | None        # {"id", "values", "reason"} when a template fits
    messages: list[dict]         # the supervisor's conversation for this turn
    supervisor_calls: int
    sql_tries: int
    asked: bool
    pending: dict | None         # a clarifying question waiting for its answer
    sql: str | None              # the SQL behind the answer
    attempted_sql: str | None    # the last SQL that ran, even if it failed
    result: dict | None          # columns and rows of that answer's query
    answer: str
    ok: bool
    error: str | None
    trace: list[dict]
    llm_calls: int
    cost_usd: float
    tokens_in: int
    tokens_out: int
    started: float
    telemetry_id: int | None     # the turn's agent.telemetry row, for the user's feedback


@dataclass
class AgentDeps:
    """What the nodes share; passed to each run, never saved in a checkpoint."""
    claude: Claude
    store: Any
    engine: Any = None                                   # None: the read-only engine
    telemetry: Callable[[dict], Any] | None = None       # None: no telemetry row


def _metered(state: TurnState, claude: Claude, before: tuple, **update) -> dict:
    """Adds this node's Claude calls, cost and tokens to the turn's totals."""
    calls, spent, t_in, t_out = before
    update.update(llm_calls=state.get("llm_calls", 0) + claude.calls - calls,
                  cost_usd=state.get("cost_usd", 0.0) + claude.spent - spent,
                  tokens_in=state.get("tokens_in", 0) + claude.tokens_in - t_in,
                  tokens_out=state.get("tokens_out", 0) + claude.tokens_out - t_out)
    return update


def _meter(claude: Claude) -> tuple:
    return claude.calls, claude.spent, claude.tokens_in, claude.tokens_out


def _trace(state: TurnState, step: str, **detail) -> list[dict]:
    return state.get("trace", []) + [{"step": step, **detail}]


def _result_of(res) -> dict:
    rows = json.loads(res.df.head(RESULT_ROWS_KEPT).to_json(orient="split", date_format="iso", index=False))
    return {"columns": rows["columns"], "rows": rows["data"], "row_count": len(res.df),
            "more_rows_exist": res.truncated}


def _tokens(obj: Any) -> int:
    return len(json.dumps(obj, default=str)) // 4


def _stop(state: TurnState, answer: str, error: str) -> dict:
    return {"route": "stopped", "answer": answer, "ok": False, "error": error,
            "trace": _trace(state, "stopped", reason=error)}


# ------------------------------------------------------------------ nodes --
def load_context(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    profile = memory.get_profile(runtime.context.store, state["user_id"])
    return {"profile": profile, "route": "", "template": None, "messages": [], "supervisor_calls": 0,
            "sql_tries": 0, "asked": False, "pending": None, "sql": None, "attempted_sql": None, "result": None,
            "answer": "", "ok": False, "error": None, "trace": [], "llm_calls": 0, "cost_usd": 0.0,
            "tokens_in": 0, "tokens_out": 0, "started": time.time(), "telemetry_id": None}


def route_template(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps, profile = runtime.context, state.get("profile", {})
    if profile.get("english_only") == "yes":   # templates can't filter by language
        return {"route": "agent", "trace": _trace(state, "router", picked=None, reason="english_only preference")}
    hits = memory.find_templates(deps.store, state["question"], k=3)
    shortlist = [TEMPLATES[h["template"]] for h in hits]
    previous = (state.get("history") or [{}])[-1].get("question")
    before = _meter(deps.claude)
    try:
        fit = router.fit_template(deps.claude, state["question"], shortlist, profile=profile,
                                  previous_question=previous)
    except BudgetExceeded:
        fit = {"template": None, "values": {}, "reason": "budget"}
    template = fit["template"]
    if template is not None:
        for p in template.params:
            if p.mesh_term and not _mesh_term_exists(fit["values"][p.name], deps.engine):
                fit = {**fit, "reason": f"{fit['values'][p.name]!r} is not a MeSH term here"}
                template = None
                break
    trace = _trace(state, "router", shortlist=[h["template"] for h in hits], shape=fit.get("shape"),
                   picked=template.id if template else None, values=fit["values"] if template else None,
                   reason=fit["reason"])
    if template is None:
        return _metered(state, deps.claude, before, route="agent", trace=trace)
    return _metered(state, deps.claude, before, route="template", trace=trace,
                    template={"id": template.id, "values": fit["values"], "asked": fit.get("asked", {}),
                              "reason": fit["reason"]})


def _mesh_term_exists(term: str, engine) -> bool:
    res = safe_execute("SELECT 1 FROM mesh_terms WHERE term = :term", {"term": term}, engine=engine, max_rows=1)
    return bool(res.ok and len(res.df))


def answer_template(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    t, values = TEMPLATES[state["template"]["id"]], state["template"]["values"]
    res = safe_execute(t.sql, values, engine=deps.engine)
    if not res.ok:   # a template should never fail; if it does, the supervisor takes the question
        return {"route": "agent", "template": None,
                "trace": _trace(state, "template_failed", template=t.id, error=res.error)}
    before = _meter(deps.claude)
    try:
        fits, answer = router.check_and_word(deps.claude, state["question"], t, state["template"].get("asked", {}), res)
    except BudgetExceeded:
        fits, answer = True, f"The query found {len(res.df):,} rows."
    if not fits:   # the rows don't answer the question as asked: the supervisor takes it
        return _metered(state, deps.claude, before, route="agent", template=None,
                        trace=_trace(state, "template_mismatch", template=t.id))
    return _metered(state, deps.claude, before, answer=answer, ok=True, sql=t.display_sql(values),
                    attempted_sql=t.display_sql(values), result=_result_of(res),
                    trace=_trace(state, "template", template=t.id, rows=len(res.df)))


def manage_context(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    history, summary = list(state.get("history", [])), state.get("summary", "")
    update: dict = {}
    before = _meter(deps.claude)
    if len(history) > SUMMARIZE_AFTER_TURNS or _tokens(history) > SUMMARIZE_AFTER_TOKENS:
        older, history = history[:-KEEP_TURNS], history[-KEEP_TURNS:]
        text = (f"Earlier summary: {summary}\n\n" if summary else "") + "\n\n".join(
            f"Q: {t['question']}\nA: {t['answer']}" for t in older)
        try:
            reply = deps.claude.ask(role="small", system=SUMMARY_SYSTEM, messages=[{"role": "user", "content": text}])
            summary = reply.text.strip() or summary
        except BudgetExceeded:
            pass
        update.update(history=history, summary=summary)
    messages = []
    for i, turn in enumerate(history):
        recent = i >= len(history) - 2
        q = turn["question"]
        if i == 0 and summary:
            q = f"(Summary of the conversation before this: {summary})\n\n{q}"
        answer = turn["answer"]
        if turn.get("sql"):
            answer += f"\n\nSQL used:\n{turn['sql']}"
        if recent and turn.get("preview"):
            answer += f"\n\nFirst rows: {json.dumps(turn['preview'], default=str)}"
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
    question = state["question"]
    prefs = "; ".join(f"{k}={v}" for k, v in sorted(state.get("profile", {}).items()))
    if prefs:
        question += f"\n\n(My saved preferences: {prefs})"
    messages.append({"role": "user", "content": question})
    if summary and not history:
        messages[0]["content"] = f"(Summary of the conversation so far: {summary})\n\n" + messages[0]["content"]
    return _metered(state, deps.claude, before, messages=messages, **update)


def supervisor(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    if state.get("supervisor_calls", 0) >= MAX_SUPERVISOR_CALLS:
        return _stop(state, _gave_up(state, "I ran out of steps for this question."), "step limit")
    if _tokens(state["messages"]) > MAX_REQUEST_TOKENS:
        return _stop(state, _gave_up(state, "This conversation got too long for one question."), "request too large")
    before = _meter(deps.claude)
    try:
        reply = deps.claude.ask(role="main", system=SUPERVISOR_SYSTEM, messages=state["messages"],
                                tools=tools.definitions(), cache_conversation=True)
    except BudgetExceeded as e:
        return _stop(state, f"I can't answer right now: the Claude budget for this project is used up. ({e})",
                     "budget")
    messages = state["messages"] + [{"role": "assistant", "content": reply.content}]
    update = dict(messages=messages, supervisor_calls=state.get("supervisor_calls", 0) + 1)
    if reply.refused:
        update.update(route="stopped", answer="I can't help with that question.", ok=False,
                      error=f"refused ({reply.refusal_category or 'no category'})",
                      trace=_trace(state, "refused", category=reply.refusal_category))
    elif reply.truncated:
        update.update(_stop(state, _gave_up(state, "My answer ran too long."), "max_tokens"))
    elif reply.tool_calls:
        update.update(trace=_trace(state, "supervisor", tools=[c["name"] for c in reply.tool_calls]))
    else:
        # ok: a query succeeded, or none was needed (a direct answer)
        update.update(answer=reply.text.strip(),
                      ok=state.get("sql") is not None or state.get("attempted_sql") is None,
                      trace=_trace(state, "answer", fell_back=reply.fell_back))
    return _metered(state, deps.claude, before, **update)


def _gave_up(state: TurnState, why: str) -> str:
    last = state.get("attempted_sql")
    return why + (f" The last SQL I tried was:\n{last}" if last else "")


def run_tools(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    calls = [b for b in state["messages"][-1]["content"] if b.get("type") == "tool_use"]
    ctx = tools.ToolContext(claude=deps.claude, store=deps.store, user_id=state["user_id"], engine=deps.engine,
                            sql_tries=state.get("sql_tries", 0), asked=state.get("asked", False))
    before = _meter(deps.claude)
    results: list[dict] = []
    pending = None
    update: dict = {}
    last_run = None
    for call in calls:
        if call["name"] == "ask_user" and not ctx.asked and pending is None:
            pending = {"id": call["id"], "index": len(results), "question": call["input"]["question"],
                       "options": call["input"].get("options") or []}
            continue
        try:
            content, is_error = tools.run_tool(ctx, call["name"], call["input"])
        except BudgetExceeded as e:
            return _metered(state, deps.claude, before, **_stop(
                state, f"I can't finish: the Claude budget for this project is used up. ({e})", "budget"))
        results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content,
                        **({"is_error": True} if is_error else {})})
        if call["name"] == "execute_sql" and ctx.last_result is not last_run:   # it really ran
            last_run = ctx.last_result
            update["attempted_sql"] = last_run.sql
            if last_run.ok:
                update.update(sql=last_run.sql, result=_result_of(last_run), error=None)
            else:
                update["error"] = last_run.error
    update.update(sql_tries=ctx.sql_tries, trace=_trace(state, "tools", calls=[
        {"tool": e["tool"], "ok": "error" not in e["output"] and e["output"].get("ok", True)} for e in ctx.log]))
    if pending is not None:
        update.update(pending={**pending, "results": results}, asked=True)
    else:
        update["messages"] = state["messages"] + [{"role": "user", "content": results}]
    return _metered(state, deps.claude, before, **update)


def clarify(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    p = state["pending"]
    answer = interrupt({"question": p["question"], "options": p["options"]})
    results = list(p["results"])
    results.insert(p["index"], {"type": "tool_result", "tool_use_id": p["id"],
                                "content": json.dumps({"user_answer": str(answer)})})
    return {"messages": state["messages"] + [{"role": "user", "content": results}], "pending": None,
            "trace": _trace(state, "clarified", question=p["question"], answer=str(answer))}


def persist(state: TurnState, runtime: Runtime[AgentDeps]) -> dict:
    deps = runtime.context
    answer = state.get("answer") or "I couldn't find an answer."
    result = state.get("result")
    entry = {"question": state["question"], "answer": answer, "sql": state.get("sql"),
             "preview": {"columns": result["columns"], "rows": result["rows"][:5]} if result else None}
    memory.remember_query(deps.store, state["user_id"], question=state["question"], sql=state.get("sql"),
                          answer=answer, ok=bool(state.get("ok")))
    telemetry_id = None
    if deps.telemetry is not None:
        hashed = memory.user_namespace(state["user_id"], "")[1]
        telemetry_id = deps.telemetry({
            "run_id": deps.claude.run_id,
            "user_id": ("guest:" if state["user_id"].startswith("guest:") else "") + hashed,
            "question": state["question"], "route": state.get("route"), "model": deps.claude.main,
            "final_sql": state.get("sql"), "ok": bool(state.get("ok")), "error": state.get("error"),
            "row_count": result["row_count"] if result else None, "sql_tries": state.get("sql_tries", 0),
            "llm_calls": state.get("llm_calls", 0), "input_tokens": state.get("tokens_in", 0),
            "output_tokens": state.get("tokens_out", 0), "cost_usd": round(state.get("cost_usd", 0.0), 6),
            "seconds": round(time.time() - state.get("started", time.time()), 2)})
    return {"history": state.get("history", []) + [entry], "answer": answer,
            "telemetry_id": telemetry_id if isinstance(telemetry_id, int) else None}


# ------------------------------------------------------------------ graph --
def _after_router(state: TurnState) -> str:
    return "answer_template" if state.get("route") == "template" else "manage_context"


def _after_template(state: TurnState) -> str:
    return "manage_context" if state.get("route") == "agent" else "persist"


def _after_supervisor(state: TurnState) -> str:
    if state.get("route") == "stopped":
        return "persist"
    last = state["messages"][-1]
    has_calls = last["role"] == "assistant" and any(b.get("type") == "tool_use" for b in last["content"])
    return "tools" if has_calls else "persist"


def _after_tools(state: TurnState) -> str:
    if state.get("route") == "stopped":
        return "persist"
    return "clarify" if state.get("pending") else "supervisor"


def build_graph(checkpointer=None):
    g = StateGraph(TurnState, context_schema=AgentDeps)
    for name, fn in (("load_context", load_context), ("route_template", route_template),
                     ("answer_template", answer_template), ("manage_context", manage_context),
                     ("supervisor", supervisor), ("tools", run_tools), ("clarify", clarify), ("persist", persist)):
        g.add_node(name, fn)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "route_template")
    g.add_conditional_edges("route_template", _after_router, ["answer_template", "manage_context"])
    g.add_conditional_edges("answer_template", _after_template, ["manage_context", "persist"])
    g.add_edge("manage_context", "supervisor")
    g.add_conditional_edges("supervisor", _after_supervisor, ["tools", "persist"])
    g.add_conditional_edges("tools", _after_tools, ["clarify", "supervisor", "persist"])
    g.add_edge("clarify", "supervisor")
    g.add_edge("persist", END)
    return g.compile(checkpointer=checkpointer)


# ------------------------------------------------------------- entry point --
@dataclass
class TurnResult:
    status: str                          # "answered", or "waiting" for the answer to a clarifying question
    answer: str
    clarifying_question: dict | None
    route: str
    sql: str | None
    result: dict | None
    trace: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    telemetry_id: int | None = None
    model: str = ""


def ask(graph, deps: AgentDeps, *, thread_id: str, user_id: str = "guest", question: str | None = None,
        clarification: str | None = None, on_step: Callable[[str, dict], None] | None = None) -> TurnResult:
    """Ask one question in a thread, or give the answer to the clarifying question it is waiting on.
    on_step(node, update) is called as each step finishes, for showing progress."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    payload = Command(resume=clarification) if clarification is not None else {"question": question,
                                                                               "user_id": user_id}
    started = time.time()
    if on_step is None:
        graph.invoke(payload, config, context=deps)
    else:
        for chunk in graph.stream(payload, config, context=deps, stream_mode="updates"):
            for node, update in chunk.items():
                if not node.startswith("__"):
                    on_step(node, update or {})
    snapshot = graph.get_state(config)
    s = snapshot.values
    waiting = bool(snapshot.interrupts)
    if not waiting and graph.checkpointer is not None:
        try:   # keep only the latest checkpoint of the thread
            graph.checkpointer.prune([thread_id], strategy="keep_latest")
        except NotImplementedError:   # the in-memory saver used in tests can't prune
            pass
    return TurnResult(status="waiting" if waiting else "answered",
                      answer="" if waiting else s.get("answer", ""),
                      clarifying_question=snapshot.interrupts[0].value if waiting else None,
                      route=s.get("route", ""), sql=s.get("sql"), result=s.get("result"),
                      trace=s.get("trace", []), llm_calls=s.get("llm_calls", 0),
                      cost_usd=s.get("cost_usd", 0.0), seconds=round(time.time() - started, 2),
                      telemetry_id=None if waiting else s.get("telemetry_id"), model=deps.claude.main)
