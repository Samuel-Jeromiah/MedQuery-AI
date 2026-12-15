"""The template path: Haiku checks whether a shortlisted template fits a question exactly and
fills its blanks, then checks the template's result and words the answer.

A template answers only when it fits exactly: the same thing counted or listed, the same shape
of answer, and a blank for every filter the question gives. Anything else goes to the
supervisor agent. Each step is one Claude Haiku 5.5 call (thinking off, about $0.0003).

Version 2, after the first evaluation run, adds two checks:
- Shape first: the fit check names the shape of answer the question wants (one number, one
  per year, a ranking...) before it picks, and code refuses a template whose family returns
  another shape.
- Answer check: after a template runs, Haiku says whether the rows answer the question as
  asked. If they don't, the question goes to the supervisor agent instead.
"""
from __future__ import annotations

import json
from typing import Any

from agent.catalog import GLOSSARY
from agent.claude import Claude
from agent.templates import BY_ID, Template
from safe_sql import ExecResult

ROUTER_VERSION = 2   # 1: the first evaluation run; 2: shape first, and the answer check

# The shape of answer each template family returns, in the fit check's own words.
SHAPES = {
    "count": "one number",
    "per_year": "one number per year",
    "breakdown": "one number per kind or type",
    "ranking": "a ranking of the top items",
    "list": "a list of articles",
    "details": "one article's details",
}
OTHER_SHAPE = "something else"

FIT_SYSTEM = """You match a question about a PubMed database of cancer immunotherapy articles to one tested SQL template, or to none.

First, name the shape of answer the question asks for, using exactly one of: {shapes}.
- "How many ...?" asks for one number, even over a range of years. It asks for one number per year only when it says so ("each year", "per year", "by year", "over time").
- A total over several kinds or types is one number; one number per kind or type is a breakdown.
- Percentages, shares, averages, comparisons and anything combining two topics are "something else": no template computes them.

Then choose a template only if it answers the question exactly as asked: it returns that shape, it counts or lists the same thing, and every filter the question gives (topic, kind of article, years, author, place, words in the text) has a blank in it. Otherwise answer "none". Answer "none" too when the question depends on an earlier question ("those", "that", "the same", "also", "instead").

Fill only the blanks the question states, and leave the others null so their defaults apply. When the question gives no years, kind or row count and the user has a saved preference for it, use the preference. A topic blank takes the exact MeSH term; these everyday words have these MeSH terms:
{glossary}

Reply with JSON: {{"question_shape": "...", "reason": "<one short sentence>", "template": "<template id or none>", "values": {{...}}}}."""

ANSWER_SYSTEM = """You check the result of a query against the question it was run for, then write the answer. The database holds PubMed articles on cancer immunotherapy.

First decide whether the result answers the question as asked: the same thing counted or listed, the same shape (one number, one per year, a ranking, a list), and the question's filters. A per-year table does not answer a question asking for one total, and a top-10 list does not answer how many articles one topic has. If it doesn't answer the question, set answers_the_question to false and leave answer empty.

If it does, write the answer:
- One or two sentences. Lead with the number, or name the top items of a list.
- Use only numbers that appear in the result.
- Say what was counted when it matters, such as the MeSH topic or the years used.
- If the result has no rows, say plainly that nothing matched.
- Don't repeat the SQL or the whole table: the app shows them.

Reply with JSON: {"answers_the_question": true or false, "answer": "..."}."""

ANSWER_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["answers_the_question", "answer"],
                 "properties": {"answers_the_question": {"type": "boolean"}, "answer": {"type": "string"}}}


def _glossary() -> str:
    return "\n".join(f"- {s.said}: {', '.join(repr(m) for m in s.mesh)}" for s in GLOSSARY)


def fit_system() -> str:
    shapes = "; ".join([*SHAPES.values(), OTHER_SHAPE])
    return FIT_SYSTEM.format(shapes=shapes, glossary=_glossary())


def _blank_schema(p) -> dict:
    base = {"type": "string", "enum": list(p.choices)} if p.choices else {"type": p.type}
    return {"anyOf": [base, {"type": "null"}]}


def fit_schema(shortlist: list[Template]) -> dict:
    """One schema for all shortlisted templates: the shape and the reason first (so they are
    decided before the choice), then the template, then all their blanks, each nullable."""
    blanks: dict[str, dict] = {}
    for t in shortlist:
        for p in t.params:
            blanks.setdefault(p.name, _blank_schema(p))
    return {"type": "object", "additionalProperties": False,
            "required": ["question_shape", "reason", "template", "values"],
            "properties": {
                "question_shape": {"type": "string", "enum": [*SHAPES.values(), OTHER_SHAPE]},
                "reason": {"type": "string"},
                "template": {"type": "string", "enum": [t.id for t in shortlist] + ["none"]},
                "values": {"type": "object", "properties": blanks, "required": list(blanks),
                           "additionalProperties": False}}}


def _describe(t: Template) -> str:
    blanks = "; ".join(
        f"{p.name} ({p.type}{', one of ' + ', '.join(p.choices) if p.choices else ''}"
        f"{', required' if p.required else f', default {p.default!r}'}): {p.description}" for p in t.params)
    return f"- {t.id}: {t.description}\n  Returns: {SHAPES[t.family]}.\n  Blanks: {blanks}"


def fit_template(claude: Claude, question: str, shortlist: list[Template], *, profile: dict[str, str],
                 previous_question: str | None) -> dict:
    """{"template": Template | None, "values", "asked", "shape", "reason"}. Never raises for a bad fit."""
    none = {"template": None, "values": {}, "asked": {}, "shape": None}
    if not shortlist:
        return {**none, "reason": "no templates"}
    prefs = "; ".join(f"{k}={v}" for k, v in sorted(profile.items())) or "none"
    message = (f"Question: {question}\n"
               f"Earlier question in this conversation: {previous_question or 'none'}\n"
               f"User's saved preferences: {prefs}\n\n"
               "Templates:\n" + "\n".join(_describe(t) for t in shortlist))
    reply = claude.ask(role="small", system=fit_system(), messages=[{"role": "user", "content": message}],
                       schema=fit_schema(shortlist))
    if reply.refused or reply.truncated or not reply.data:
        return {**none, "reason": "the fit check gave no answer"}
    shape, reason = reply.data.get("question_shape"), reply.data.get("reason", "")
    template = BY_ID.get(reply.data["template"])
    if template is None:
        return {**none, "shape": shape, "reason": reason}
    if SHAPES[template.family] != shape:   # the template returns another shape of answer
        return {**none, "shape": shape,
                "reason": f"the question wants {shape}, but {template.id} returns {SHAPES[template.family]}"}
    wanted = {p.name for p in template.params}
    asked = {k: v for k, v in reply.data["values"].items() if k in wanted and v is not None}
    try:
        values = template.bind(asked)
    except ValueError as e:
        return {**none, "shape": shape, "reason": f"the blanks didn't check out: {e}"}
    return {"template": template, "values": values, "asked": asked, "shape": shape, "reason": reason}


def preview(res: ExecResult, rows: int = 10) -> dict[str, Any]:
    """The first rows of a result, JSON-ready."""
    first = json.loads(res.df.head(rows).to_json(orient="split", date_format="iso", index=False))
    return {"columns": first["columns"], "rows": first["data"], "row_count": len(res.df),
            "more_rows_exist": res.truncated}


def check_and_word(claude: Claude, question: str, template: Template, asked: dict,
                   res: ExecResult) -> tuple[bool, str]:
    """(answers the question, answer). Haiku sees only the values the question set, not
    placeholder defaults such as the year 2100. If it can't check, the plain row count stands."""
    message = (f"Question: {question}\n\nWhat the query computed: {template.description} "
               f"It returns {SHAPES[template.family]}.\n"
               f"Filters taken from the question: {json.dumps(asked, sort_keys=True) if asked else 'none'}\n\n"
               f"Result: {json.dumps(preview(res), default=str)}")
    reply = claude.ask(role="small", system=ANSWER_SYSTEM, messages=[{"role": "user", "content": message}],
                       schema=ANSWER_SCHEMA)
    if reply.refused or reply.truncated or not reply.data:
        n = len(res.df)
        return True, ("Nothing matched." if n == 0 else f"The query found {n:,} row{'s' if n != 1 else ''}.")
    return bool(reply.data["answers_the_question"]), reply.data["answer"].strip()
