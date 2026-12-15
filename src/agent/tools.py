"""The agent's 12 tools: what the supervisor model can call.

Each tool is a plain Python function with a strict JSON schema (strict: true, so the model's
arguments always match it). definitions() gives the list sent to Claude, sorted by name so the
prompt prefix stays byte-identical and cacheable. run_tool() runs one call and returns the
JSON text for its tool_result.

Three tools call Claude themselves: generate_sql (the main model, the SQL writer) and
select_tables and explain_sql (Haiku). execute_sql goes through safe_execute(), so model-written
SQL is checked and runs as the read-only user, at most 3 times per question.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from agent import memory
from agent.catalog import TABLES, render_rules, render_schema, table_summaries
from agent.claude import BudgetExceeded, Claude
from agent.templates import BY_ID as TEMPLATES_BY_ID
from safe_sql import ExecResult, safe_execute
from sql_guard import extract_sql

TABLE_NAMES = list(TABLES)
MAX_SQL_TRIES = 3
ROWS_SHOWN = 10


@dataclass
class ToolContext:
    """What the tools share during one question: the Claude connection, the store, the user,
    and what happened so far (for the retry limit and the step trace)."""
    claude: Claude
    store: Any
    user_id: str = "guest"
    engine: Any = None                       # None: the read-only engine
    max_sql_tries: int = MAX_SQL_TRIES
    sql_tries: int = 0
    asked: bool = False
    last_sql: str | None = None
    last_result: ExecResult | None = None
    pending_question: dict | None = None
    log: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, dict]
    run: Callable[..., dict]

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "strict": True,
                "input_schema": {"type": "object", "properties": self.properties,
                                 "required": list(self.properties), "additionalProperties": False}}


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


_TEXT = {"type": "string"}
_TABLE_LIST = {"type": "array", "items": {"type": "string", "enum": TABLE_NAMES}}


# ------------------------------------------------------------ SQL writer --
SQL_SCHEMA = {"type": "object", "properties": {"sql": _TEXT, "assumptions": _TEXT},
              "required": ["sql", "assumptions"], "additionalProperties": False}


@lru_cache(maxsize=2)
def sql_writer_system(rules: bool = True) -> str:
    """The SQL writer's instructions. Identical for every question, so they are cached.
    rules=False gives the "schema only" step of the Part 4 ladder."""
    text = f"""You write one PostgreSQL query that answers a question about the PubMed articles in this database.

Reply with JSON only: {{"sql": "...", "assumptions": "..."}}.
- sql: a single SELECT (WITH ... SELECT is fine) over the tables below. No comments and no semicolon.
- assumptions: one short sentence on how you read the question, such as the MeSH term or years you chose. Use "" when nothing needed deciding.

Database schema

{render_schema()}"""
    return text + ("\n\n" + render_rules() if rules else "")


def sql_writer_message(question: str, *, examples: list[dict] | None = None, tables: list[str] | None = None,
                       base_sql: str | None = None, failed_sql: str | None = None, error: str | None = None) -> str:
    """The changing part: similar solved questions, then the question. A follow-up adds the earlier
    query to adapt. A retry sends the question, the failed SQL and the database's own error
    (the schema is in the instructions)."""
    parts = []
    if examples and not failed_sql:
        parts.append("Similar solved questions:\n\n" + "\n\n".join(
            f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples))
    if tables:
        parts.append("Tables most relevant to this question: " + ", ".join(tables))
    if base_sql and not failed_sql:
        parts.append(f"This is a follow-up. The earlier question's SQL, to adapt:\n{base_sql}")
    parts.append(f"Question: {question}")
    if failed_sql:
        parts.append(f"This SQL failed:\n{failed_sql}\n\nDatabase error:\n{error}\n\nTry again.")
    return "\n\n".join(parts)


def write_sql(claude: Claude, question: str, *, examples: list[dict] | None = None, tables: list[str] | None = None,
              base_sql: str | None = None, failed_sql: str | None = None, error: str | None = None,
              rules: bool = True) -> dict:
    """One call to the SQL writer. Returns {"sql", "assumptions"} or {"error"}."""
    reply = claude.ask(role="main", system=sql_writer_system(rules),
                       messages=[{"role": "user", "content": sql_writer_message(
                           question, examples=examples, tables=tables, base_sql=base_sql,
                           failed_sql=failed_sql, error=error)}],
                       schema=SQL_SCHEMA)
    if reply.refused:
        return {"error": "Claude declined to write SQL for this question.", "category": reply.refusal_category}
    if reply.truncated:
        return {"error": "The SQL writer ran out of room. Try a narrower question."}
    return {"sql": extract_sql(reply.data["sql"]), "assumptions": reply.data["assumptions"]}


# ------------------------------------------------------------------ tools --
def _find_template(ctx: ToolContext, question: str) -> dict:
    found = []
    for hit in memory.find_templates(ctx.store, question, k=3):
        t = TEMPLATES_BY_ID[hit["template"]]
        found.append({"template": t.id, "score": hit["score"], "description": t.description,
                      "blanks": {p.name: p.description for p in t.params}, "sql": t.sql})
    return {"templates": found}


def _select_tables(ctx: ToolContext, question: str) -> dict:
    reply = ctx.claude.ask(
        role="small",
        system="Choose the tables needed to answer a question about this PubMed database.\n\n"
               f"{table_summaries()}\n\nReply with JSON: {{\"tables\": [...]}}, using only these table names.",
        messages=[{"role": "user", "content": question}],
        schema={"type": "object", "properties": {"tables": _TABLE_LIST}, "required": ["tables"],
                "additionalProperties": False})
    if reply.refused or reply.truncated:
        return {"error": "Could not choose tables; use get_schema with all of them."}
    return {"tables": [t for t in TABLE_NAMES if t in reply.data["tables"]]}


def _get_schema(ctx: ToolContext, tables: list[str]) -> dict:
    return {"schema": render_schema(tables or TABLE_NAMES), "rules": render_rules()}


def _find_examples(ctx: ToolContext, question: str) -> dict:
    return {"examples": memory.find_examples(ctx.store, question, k=5)}


def _generate_sql(ctx: ToolContext, question: str, tables: list[str] | None, base_sql: str | None,
                  failed_sql: str | None, error: str | None) -> dict:
    examples = None if failed_sql else memory.find_examples(ctx.store, question, k=5)
    out = write_sql(ctx.claude, question, examples=examples, tables=tables, base_sql=base_sql,
                    failed_sql=failed_sql, error=error)
    if "sql" in out:
        ctx.last_sql = out["sql"]
    return out


def _explain_sql(ctx: ToolContext, sql: str, question: str) -> dict:
    reply = ctx.claude.ask(
        role="small",
        system="Explain what a SQL query computes for someone who doesn't read SQL, in two or three plain "
               "sentences: what is counted or listed, which filters apply, and any caveat worth knowing "
               "(for example, that counts by MeSH main topic leave out articles without MeSH terms). "
               "Don't repeat the SQL.",
        messages=[{"role": "user", "content": f"Question: {question}\n\nSQL:\n{sql}"}])
    if reply.refused or not reply.text.strip():
        return {"error": "No explanation available."}
    return {"explanation": reply.text.strip()}


def _execute_sql(ctx: ToolContext, sql: str) -> dict:
    if ctx.sql_tries >= ctx.max_sql_tries:
        return {"ok": False, "tries_left": 0,
                "error": f"No tries left: {ctx.max_sql_tries} queries already ran for this question. "
                         "Stop, and explain what went wrong, showing the last SQL."}
    ctx.sql_tries += 1
    res = safe_execute(sql, engine=ctx.engine)
    ctx.last_sql, ctx.last_result = res.sql, res
    out: dict[str, Any] = {"ok": res.ok, "tries_left": ctx.max_sql_tries - ctx.sql_tries}
    if res.ok:
        first = json.loads(res.df.head(ROWS_SHOWN).to_json(orient="split", date_format="iso", index=False))
        out.update(row_count=len(res.df), more_rows_exist=res.truncated, columns=first["columns"],
                   first_rows=first["data"])
    else:
        out.update(error=res.error, blocked_by_safety_check=res.blocked)
    return out


def _search_past_queries(ctx: ToolContext, query: str) -> dict:
    return {"past_queries": memory.past_queries(ctx.store, ctx.user_id, query, k=5)}


def _get_profile(ctx: ToolContext) -> dict:
    return {"preferences": memory.get_profile(ctx.store, ctx.user_id)}


def _save_preference(ctx: ToolContext, key: str, value: str) -> dict:
    return {"saved": {key: memory.save_preference(ctx.store, ctx.user_id, key, value)}}


def _remove_preference(ctx: ToolContext, key: str) -> dict:
    return {"removed": key, "existed": memory.remove_preference(ctx.store, ctx.user_id, key)}


def _ask_user(ctx: ToolContext, question: str, options: list[str] | None) -> dict:
    if ctx.asked:
        return {"error": "A clarifying question was already asked for this question. Go with the most "
                         "reasonable reading, and say what you assumed."}
    ctx.asked = True
    ctx.pending_question = {"question": question, "options": options or []}
    return {"status": "Waiting for the user's answer."}


_PREF_KEY = {"type": "string", "enum": list(memory.PREFERENCES)}
_PREF_LIST = "; ".join(f"{k}: {d}" for k, d in ((k, v[0]) for k, v in memory.PREFERENCES.items()))

TOOLS: tuple[Tool, ...] = tuple(sorted((
    Tool("ask_user",
         "Ask the user one clarifying question, only when the request is truly ambiguous and a wrong guess "
         "would mislead (for example 'recent' with no years, or a name that matches several people). At "
         "most once per question. Prefer a reasonable reading that you state in the answer.",
         {"question": _TEXT, "options": _nullable({"type": "array", "items": _TEXT})}, _ask_user),
    Tool("execute_sql",
         "Run one SELECT on the database (read-only, 5-second limit). Returns the row count and the first "
         "10 rows. If it fails, call generate_sql again with failed_sql and error. At most 3 runs per "
         "question. A result of 0 rows is not an error: check that the filters were right.",
         {"sql": _TEXT}, _execute_sql),
    Tool("explain_sql",
         "Explain in plain words what a query computes. Use it when the user asks how an answer was worked out.",
         {"sql": _TEXT, "question": _TEXT}, _explain_sql),
    Tool("find_examples",
         "Find the solved questions most similar to a question, with their SQL. generate_sql already sees "
         "the 5 closest; use this to check how a similar question was answered.",
         {"question": _TEXT}, _find_examples),
    Tool("find_template",
         "Find the tested SQL templates closest to a question, with their SQL and blanks, to adapt a proven "
         "query shape. Common questions are answered by templates before you are called.",
         {"question": _TEXT}, _find_template),
    Tool("generate_sql",
         "Write the SQL for a question about the data. Pass the complete question: for a follow-up, combine "
         "it with what came before, and pass the earlier answer's SQL as base_sql. After execute_sql fails, "
         "call this again with failed_sql and the error to get a corrected query. tables is optional; it "
         "narrows the writer's focus.",
         {"question": _TEXT, "tables": _nullable(_TABLE_LIST), "base_sql": _nullable(_TEXT),
          "failed_sql": _nullable(_TEXT), "error": _nullable(_TEXT)}, _generate_sql),
    Tool("get_profile",
         "Get this user's saved preferences, such as a default year range or row limit.",
         {}, _get_profile),
    Tool("get_schema",
         "Get the columns, meanings, sample values and joins of some tables, plus the PubMed rules. Use it to "
         "answer questions about the data itself, or to check a column before asking the user.",
         {"tables": _TABLE_LIST}, _get_schema),
    Tool("remove_preference",
         "Remove one of this user's saved preferences.",
         {"key": _PREF_KEY}, _remove_preference),
    Tool("save_preference",
         f"Save a standing preference the user states ('from now on only show reviews'). Keys: {_PREF_LIST}",
         {"key": _PREF_KEY, "value": _TEXT}, _save_preference),
    Tool("search_past_queries",
         "Search this user's earlier questions and answers by meaning. Use it when the user refers to "
         "something they asked before.",
         {"query": _TEXT}, _search_past_queries),
    Tool("select_tables",
         "Choose which of the 6 tables a question needs. Optional: generate_sql always sees the full schema.",
         {"question": _TEXT}, _select_tables),
), key=lambda t: t.name))

BY_NAME: dict[str, Tool] = {t.name: t for t in TOOLS}


def definitions() -> list[dict]:
    """The tool list for Claude, always in the same order."""
    return [t.definition() for t in TOOLS]


def run_tool(ctx: ToolContext, name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (JSON text for the tool_result, is_error). A budget stop is not caught."""
    tool = BY_NAME.get(name)
    if tool is None:
        result, is_error = {"error": f"There is no tool called {name}."}, True
    else:
        try:
            result, is_error = tool.run(ctx, **tool_input), False
        except BudgetExceeded:
            raise
        except (ValueError, KeyError, TypeError) as e:
            result, is_error = {"error": str(e)}, True
    ctx.log.append({"tool": name, "input": tool_input, "output": result})
    return json.dumps(result, sort_keys=True, default=str), is_error
