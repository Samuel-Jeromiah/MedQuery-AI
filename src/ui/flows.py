"""The Overview page's parts and clickable flows, built from page elements rather than images.

system() holds the parts of the architecture, which ui.architecture draws. In the flows (the
agent's steps, and the demo's path without the API) each step is a button: arrows join them in
rows, and the step you click (shown in plum) explains itself in the panel below.

AGENT_EDGES is the agent's real graph: tests/test_project_page.py checks it against
agent.graph.build_graph(), so the picture can't drift from the code.
"""
from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from agent.examples import EXAMPLES
from agent.graph import MAX_SUPERVISOR_CALLS
from agent.templates import TEMPLATES
from agent.tools import MAX_SQL_TRIES, TOOLS


@dataclass(frozen=True)
class Node:
    title: str
    icon: str
    details: str          # markdown, shown when the node is clicked
    short: str = ""       # one line, always shown in the architecture diagram


Rows = list[tuple[str, list[str]]]   # (row label, node keys and connectors such as "→")

ACROSS, UP_DOWN = ("→", "⇄"), ("⇅", "↓", "↑")   # the connectors a Lane's grid may hold


@dataclass(frozen=True)
class Lane:
    """One lane of the architecture diagram, as a grid. In a row of parts, the even columns hold
    parts and the odd columns the arrows between them; the rows in between hold the links up and
    down. A connector may carry a word or two after a space, such as "→ fits". "" is an empty cell."""
    label: str
    note: str
    grid: tuple[tuple[str, ...], ...]
    main: int = 0          # the row the lane's story runs along

    def parts(self, nodes: dict[str, Node]) -> list[str]:
        return [cell for row in self.grid for cell in row if cell in nodes]


def _pick(state_key: str, node: str) -> None:
    st.session_state[state_key] = node


def flow(name: str, rows: Rows, nodes: dict[str, Node], default: str) -> None:
    """Draw the rows of clickable nodes, then the clicked node's details."""
    state_key = f"flow_{name}"
    selected = st.session_state.get(state_key, default)
    for label, items in rows:
        with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=True):
            st.markdown(f":gray[{label}]", width=150)
            for item in items:
                if item in nodes:
                    node = nodes[item]
                    st.button(node.title, icon=node.icon, key=f"{state_key}_{item}",
                              type="primary" if item == selected else "secondary", on_click=_pick,
                              args=(state_key, item))
                else:
                    st.markdown(f":gray[**{item}**]", width="content")
    node = nodes[selected]
    with st.container(border=True):
        st.markdown(f"{node.icon} **{node.title}**")
        st.markdown(node.details)
    st.caption("Click any part to see what it does.")


# --------------------------------------------------------------------- the system --
def system(articles: int | None = None) -> tuple[list[Lane], dict[str, Node]]:
    """The whole architecture: every part, and the three lanes that draw it."""
    count = f"{articles:,}" if articles else "all the"
    tools = ", ".join(f"`{t.name}`" for t in TOOLS)
    nodes = {
        # 1. the data pipeline
        "pubmed": Node("PubMed", ":material/public:",
                       "Where the data comes from. PubMed's E-utilities: *Esearch* finds the IDs of the articles "
                       "on cancer immunotherapy, and *Efetch* returns each record: title, abstract, authors and "
                       "their affiliations, journal, MeSH topics, publication types and keywords.",
                       "E-utilities: Esearch and Efetch"),
        "etl": Node("ETL", ":material/sync:",
                    "`src/etl.py` loads the data and keeps it fresh. PubMed returns at most 10,000 IDs per search, "
                    "so big searches are split into date ranges. Records load in chunks of 500, each in its own "
                    "transaction, with retries. A fingerprint of each record means a re-run rewrites only what "
                    "changed, and every run is logged in `etl_runs`.",
                    "chunks of 500, upserts, restartable"),
        "postgres": Node("Postgres on Neon", ":material/database:",
                         f"Two schemas. `public`: 6 normalized tables with {count} articles, their journals, "
                         "authors and MeSH topics, a trigram index for fast text search, and `etl_runs`, the log of "
                         "every load. `agent`: the memory, the checkpoints, the telemetry and the spend ledger, "
                         "which the read-only user can't see.",
                         f"6 tables, {count} articles, pgvector"),
        # 2. the UI and the agent
        "app": Node("Streamlit UI", ":material/web:",
                    "You sign in with Google (your recent questions are kept between visits) or as a guest. "
                    "Three pages: Overview (this one), Explore and Results. On the Explore page, **Ask** sends "
                    "your question to the agent, and **Browse** reads the articles.",
                    "sign in, then Ask or Browse"),
        "browse": Node("Browse", ":material/travel_explore:",
                       "The Explore page's other mode: search titles and abstracts, filter by years, journals and "
                       "kind, and read any article. Its SQL is written in advance and parameterized "
                       "(`src/queries.py`), so no model is involved, and it reads the tables directly.",
                       "fixed SQL, straight to Postgres"),
        "router": Node("Template router", ":material/alt_route:",
                       "First your saved preferences and similar past questions are loaded. Then the closest of "
                       f"the {len(TEMPLATES)} tested templates are found by meaning (fastembed and pgvector), and "
                       "Claude Haiku checks that one really fits the question's shape and fills in its blanks. Its "
                       "SQL runs with the values bound as parameters, and a check confirms the result answers the "
                       "question. If none fits, the supervisor takes over.",
                       "a tested template answers, if one fits"),
        "memory": Node("Memory", ":material/neurology:",
                       "The agent's memory, in the `agent` schema. A store searched by meaning (fastembed "
                       f"embeddings in pgvector) holds the {len(TEMPLATES)} templates, the {len(EXAMPLES)} solved "
                       "questions and each user's past questions and preferences. LangGraph checkpoints keep each "
                       "chat's state, so a clarifying question can wait for its answer.",
                       f"{len(TEMPLATES)} templates, {len(EXAMPLES)} solved questions, your history"),
        "supervisor": Node("Supervisor", ":material/smart_toy:",
                           "When no template fits, Claude (Opus, Sonnet or Haiku) reads the question, with earlier "
                           "turns summarized once a chat gets long, and picks the next tool until it can answer: at "
                           f"most {MAX_SUPERVISOR_CALLS} steps and {MAX_SQL_TRIES} SQL runs per question. When a "
                           "question is truly unclear (\"which Wang?\"), it pauses and asks you.",
                           "when none fits, Claude picks the tools"),
        "tools": Node(f"Tools ({len(TOOLS)})", ":material/build:",
                      f"The supervisor's tools: {tools}. `generate_sql` calls the SQL writer, and `execute_sql` "
                      "sends its SQL through the safety layers.",
                      "write SQL, run it, look things up"),
        "writer": Node("SQL writer", ":material/edit_note:",
                       "Behind `generate_sql`: Claude writes one SELECT from the schema, PubMed's naming rules (PD-L1 "
                       f"is the MeSH term \"B7-H1 Antigen\") and the 5 most similar of the {len(EXAMPLES)} solved "
                       "questions. When a query fails, it gets the failed SQL and the database's own error back "
                       "and tries again.",
                       "schema, rules, 5 closest examples"),
        "claude": Node("Claude API", ":material/auto_awesome:",
                       "Claude Haiku 5.5 checks template fits; the supervisor and the SQL writer run on Haiku, "
                       "Sonnet or Opus 5.5. Every call goes through one connection, which caches the stable part "
                       "of the prompt and handles refusals.",
                       "Haiku, Sonnet or Opus 5.5"),
        "ledger": Node("Spend ledger", ":material/receipt_long:",
                       "Each Claude call's exact cost, from the response's own token counts, with what it was for "
                       "(live questions, the evaluation or a check). A call that could take the total past the $5 "
                       "budget is refused before it is made. The Results page shows the spend.",
                       "every call priced; a hard $5 budget"),
        "safety": Node("Safety layers", ":material/shield:",
                       "Every query, from a template or written by Claude, runs through `safe_sql`: the sqlglot "
                       "guard (exactly one SELECT on the 6 PubMed tables, no risky functions), a read-only "
                       "database user, a read-only transaction and a 5-second time limit.",
                       "sqlglot guard, read-only, 5 s"),
        "readonly": Node("Postgres, read-only", ":material/lock:",
                         "The same database, reached only as the user `medquery_ro`, which can read the 6 PubMed "
                         "tables and nothing else.",
                         "as medquery_ro: 6 tables only"),
        "answer": Node("Answer", ":material/article:",
                       "The answer in words, with the rows (and a CSV), the SQL that ran and how it was found. It "
                       "goes into your history, and you can rate it.",
                       "words, rows and the SQL"),
        "telemetry": Node("Telemetry", ":material/monitoring:",
                          "A row for every question: the route (a template or the supervisor), the model, the number "
                          "of Claude calls, the cost and the time, plus your thumbs up or down.",
                          "a row per question: route, cost, time"),
        # 3. the evaluation
        "gold": Node("Gold set", ":material/fact_check:",
                     "20 questions the agent never sees (6 easy, 8 medium, 6 hard), each with a hand-written gold "
                     "query.",
                     "20 questions with known answers"),
        "runner": Node("Eval runner", ":material/play_circle:",
                       "`evals/run_eval.py` puts every gold question to each model (Haiku, Sonnet and Opus) in each "
                       "setup: the full agent, one pass of the SQL writer, and a ladder of improvements on "
                       "Haiku. Every Claude call is priced in the ledger, and a run stops itself at its "
                       "spending cap.",
                       "each model, each setup"),
        "score": Node("Scoring", ":material/rule:",
                      "`evals/scoring.py` runs the gold query and compares rows: an answer is right when its rows "
                      "match the gold rows, however its SQL is written.",
                      "rows compared with the gold rows"),
        "results": Node("Results page", ":material/insights:",
                        "Accuracy, cost and time for each model and setup, computed live from the run files. It's "
                        "the last page.",
                        "accuracy, cost and time"),
    }
    _ = ""
    lanes = [
        Lane("Data pipeline", "loads the articles and keeps them fresh", (
            ("pubmed", "→", "etl", "→", "postgres"),
        )),
        Lane("UI and agent", "what happens when you ask", (
            (_,        _,   "memory",       _,        _,        _,   _,          _,   _),
            (_,        _,   "⇅",            _,        _,        _,   _,          _,   _),
            ("app",    "→", "router",       "→ fits", "safety", "→", "readonly", "→", "answer"),
            ("↓",      _,   "↓ none fits",  _,        "↑",      _,   _,          _,   "↓"),
            ("browse", _,   "supervisor",   "⇄",      "tools",  "→", "writer",   _,   "telemetry"),
            (_,        _,   "⇅",            _,        _,        _,   _,          _,   _),
            (_,        _,   "claude",       "→",      "ledger", _,   _,          _,   _),
        ), main=2),
        Lane("Evaluation", "how the agent is measured", (
            ("gold", "→", "runner", "→", "score", "→", "results"),
        )),
    ]
    return lanes, nodes


# ------------------------------------------------------ a question, in the live demo --
def free_question() -> tuple[Rows, dict[str, Node]]:
    families = {}
    for t in TEMPLATES:
        families.setdefault(t.family, []).append(t.id)
    nodes = {
        "q": Node("Your question", ":material/chat:", "Anything about the articles, in plain English."),
        "talk": Node("Small talk?", ":material/waving_hand:",
                     "\"hi\", \"thanks\" or \"what can you do\" get a fixed reply with example questions. "
                     "No query runs."),
        "read": Node("Read it", ":material/manage_search:",
                     "Rules find the question's **shape** (a count, a yearly trend, a top list, a breakdown, a "
                     "list or one article), its **subject** (a MeSH topic, words to look for, an author, a place "
                     "or a PMID) and its **filters** (years, kind of article, how many). Everyday names become "
                     "MeSH terms: PD-L1 is \"B7-H1 Antigen\", CAR-T cells are \"Receptors, Chimeric Antigen\"."),
        "pick": Node("Pick a template", ":material/view_list:",
                     f"One tested template for each shape and subject. The {len(TEMPLATES)} templates: "
                     + "; ".join(f"**{fam.replace('_', ' ')}**: {', '.join(ids)}" for fam, ids in families.items())
                     + "."),
        "check": Node("Nothing left out?", ":material/rule:",
                      "The template is refused if it would leave part of the question out: a kind or years it "
                      "can't filter on, a second topic, a journal, two answers in one, or any word the rules "
                      "didn't understand. Such an answer would look right and be wrong."),
        "run": Node("Run it safely", ":material/shield:",
                    "The template's SQL runs with the values bound as parameters, through the safety layers: "
                    "checked by sqlglot, read-only user and transaction, 5-second limit."),
        "card": Node("Answer card", ":material/article:",
                     "The answer in words, the rows (with a CSV), the SQL, and how the question was read. "
                     "No AI was called, so it cost nothing."),
        "solved": Node("A solved question?", ":material/task_alt:",
                       f"When no template fits, the closest of the {len(EXAMPLES)} solved questions answers, but "
                       "only when it is nearly the same question (92% similar or more) with the same numbers. "
                       "Its SQL runs as written."),
        "suggest": Node("Suggestions", ":material/lightbulb:",
                        "Otherwise there is no answer, rather than a guess, and the card offers the closest "
                        "questions it can answer: one click asks them."),
    }
    rows: Rows = [
        ("Every question", ["q", "→", "talk", "→", "read", "→", "pick", "→", "check", "→", "run", "→", "card"]),
        ("If no template fits", ["solved", "otherwise", "suggest"]),
    ]
    return rows, nodes


# ------------------------------------------------------ a question, in the Claude agent --
# The agent's graph, as in agent.graph.build_graph(); "question" and "answer" stand for its start
# and end. The test compares these edges with the real graph.
AGENT_EDGES = (
    ("question", "load_context"), ("load_context", "route_template"),
    ("route_template", "answer_template"), ("route_template", "manage_context"),
    ("answer_template", "manage_context"), ("answer_template", "persist"),
    ("manage_context", "supervisor"), ("supervisor", "tools"), ("supervisor", "persist"),
    ("tools", "supervisor"), ("tools", "clarify"), ("tools", "persist"),
    ("clarify", "supervisor"), ("persist", "answer"),
)


def agent_question() -> tuple[Rows, dict[str, Node]]:
    tools = ", ".join(f"`{t.name}`" for t in TOOLS)
    nodes = {
        "question": Node("Your question", ":material/chat:", "A question, plus the conversation so far."),
        "load_context": Node("Load context", ":material/person_search:",
                             "Your saved preferences (for example \"only reviews\" or \"since 2020\") and similar "
                             "questions you asked before."),
        "route_template": Node("Route to a template", ":material/alt_route:",
                               f"The closest of the {len(TEMPLATES)} tested templates are found by meaning with "
                               "pgvector. Claude Haiku checks that one really fits the question's shape, and "
                               "fills in its blanks."),
        "answer_template": Node("Answer from template", ":material/bolt:",
                                "It runs read-only, and a check confirms the result answers the question. If "
                                "it doesn't, the agent takes over."),
        "manage_context": Node("Manage context", ":material/history:",
                               "Earlier turns of the conversation, summarized once it gets long."),
        "supervisor": Node("Supervisor", ":material/smart_toy:",
                           f"Claude (Opus, Sonnet or Haiku) picks the next tool. A failed query goes back with "
                           f"the database's own error. At most {MAX_SUPERVISOR_CALLS} steps and {MAX_SQL_TRIES} "
                           "SQL runs per question."),
        "tools": Node(f"Tools ({len(TOOLS)})", ":material/build:", f"The supervisor's tools: {tools}."),
        "clarify": Node("Clarify", ":material/help:",
                        "When a question is truly ambiguous (\"which Wang?\"), it pauses and asks you."),
        "persist": Node("Persist", ":material/save:",
                        "Your question and answer go to your history, and a telemetry row records the route, "
                        "cost and time."),
        "answer": Node("Answer", ":material/article:", "The answer in words, with its SQL and rows."),
    }
    rows: Rows = [
        ("A template fits", ["question", "→", "load_context", "→", "route_template", "→", "answer_template",
                             "→", "persist", "→", "answer"]),
        ("None fits, or it misses", ["manage_context", "→", "supervisor", "⇄", "tools", "→", "clarify"]),
    ]
    return rows, nodes
