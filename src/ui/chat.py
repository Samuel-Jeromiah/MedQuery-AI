"""Ask mode on the Explore page: free answers, one card per question. No AI is called, ever.

- Each question goes to free_answer: rules read it, and a tested template or a solved question
  answers it with SQL that runs read-only on the real data. When nothing fits, the card says so
  and offers close questions it can answer. Small talk gets a fixed reply.
- Each answer is a card: the answer in words, badges (what answered it, $0, the time), and tabs
  for the rows (with a CSV), the SQL, and how the question was matched. Thumbs up or down are saved.
- Beside the chat: New chat, and your recent questions to ask again.
"""
from __future__ import annotations

import uuid

import pandas as pd
import sqlglot
import streamlit as st
from sqlalchemy import text

import free_answer
from agent import memory, telemetry
from agent.examples import EXAMPLES as SOLVED
from agent.templates import TEMPLATES
from db import ReadOnlyNotConfigured, get_engine
from safe_sql import safe_execute
from ui import data, session
from ui.components import PAGE_WIDTH, plain

MODE = "Ask a question"   # the Explore page's mode switch value for this mode
EXAMPLES = (
    "What are the most common main topics in reviews since 2022?",
    "How many articles about CAR-T cells came out each year since 2015?",
    "How many articles mention pembrolizumab since 2018?",
    "Show the newest articles by Laurence Zitvogel",
)
BADGES = {"template": ":primary-badge[:material/verified: Tested template]",
          "example": ":primary-badge[:material/task_alt: Solved question]",
          "none": ":gray-badge[:material/help: No answer]",
          "error": ":red-badge[:material/error: Didn't run]"}
COLUMNS = (2.4, 1)          # the conversation, and the panel beside it
COLUMN_GAP = "large"


# ------------------------------------------------------------------ resources --
@st.cache_resource(show_spinner=False)
def _store():
    """The search by meaning: templates, solved questions and people's past questions (pgvector,
    with the embedding model running here on the server)."""
    return memory.get_store()


@st.cache_resource(show_spinner="Getting ready")
def _knowledge() -> free_answer.Knowledge:
    with get_engine().connect() as c:
        mesh = [r[0] for r in c.execute(text("SELECT term FROM mesh_terms"))]
        journals = [r[0] for r in c.execute(text("SELECT name FROM journals"))]
    return free_answer.knowledge(mesh, journals)


def greeting() -> str:
    n = data.article_count()
    return (f"Hi! I'm MedQuery. I answer questions about the {f'{n:,} ' if n else ''}PubMed articles on cancer "
            "immunotherapy for free: your question is matched to tested queries, and they run on the real data. "
            "No AI is called. Try one of these:")


def pretty_sql(sql: str) -> str:
    """The SQL laid out on several lines for reading. Only the layout changes; if sqlglot can't
    lay it out, it's shown as it ran."""
    try:
        return sqlglot.transpile(sql, read="postgres", write="postgres", pretty=True)[0]
    except Exception:
        return sql


def result_frame(turn: dict) -> pd.DataFrame | None:
    if not turn.get("rows"):
        return None
    df = pd.DataFrame(turn["rows"], columns=turn["columns"])
    return df.rename(columns={c: c.replace("_", " ").strip().capitalize() for c in df.columns})


# ----------------------------------------------------------------- state --
def state():
    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("thread_id", uuid.uuid4().hex)
    return ss


def queue(question: str) -> None:
    """Ask this next (an example, a recent question or a suggestion), in Ask mode."""
    st.session_state.queued = question
    st.session_state.app_mode = MODE


def new_chat() -> None:
    ss = st.session_state
    ss.chat, ss.thread_id = [], uuid.uuid4().hex
    ss.pop("queued", None)


# ------------------------------------------------------------ one answer --
def badges(turn: dict) -> str:
    parts = [BADGES.get(turn["kind"], "")]
    if turn["kind"] == "template":
        parts.append(f":gray-badge[{turn['matched']}]")
    parts += [":gray-badge[:material/money_off: No AI · \\$0]", f":gray-badge[:material/timer: {turn['seconds']:.1f} s]"]
    return " ".join(p for p in parts if p)


def _feedback(turn: dict) -> None:
    tid = turn.get("telemetry_id")
    if tid is None:
        return

    def save():
        value = st.session_state.get(f"fb_{tid}")
        if value is not None:
            telemetry.set_feedback(tid, 1 if value == 1 else -1)
            turn["feedback"] = value

    def save_note():
        telemetry.set_feedback(tid, -1, st.session_state.get(f"note_{tid}"))

    st.feedback("thumbs", key=f"fb_{tid}", on_change=save)
    if turn.get("feedback") == 0:
        st.text_input("What was wrong? (optional)", key=f"note_{tid}", on_change=save_note)


def _offers(questions: list[str], key: str) -> None:
    with st.container(horizontal=True, wrap=True, gap="small"):
        for j, q in enumerate(questions):
            st.button(q, key=f"{key}_{j}", icon=":material/arrow_outward:", on_click=queue, args=(q,))


def show_turn(turn: dict, i: int) -> None:
    """One question and its answer, as a card."""
    with st.container(border=True):
        st.markdown(f":material/person: **{plain(turn['question'])}**")
        st.markdown(turn["text"])
        if turn["kind"] == "small_talk":
            _offers(list(EXAMPLES), f"hello_{i}")
            return
        st.markdown(badges(turn))
        if turn["kind"] == "none":
            if turn.get("suggestions"):
                st.caption("Close questions it can answer:")
                _offers(turn["suggestions"], f"offer_{i}")
            with st.expander("Why there's no answer"):
                for line in turn["steps"]:
                    st.markdown(f"- {line}")
            return
        df = result_frame(turn)
        names = (["Table"] if df is not None else []) + (["SQL"] if turn.get("sql") else []) + ["How it was matched"]
        tabs = dict(zip(names, st.tabs(names, key=f"tabs_{i}")))
        if df is not None:
            with tabs["Table"]:
                st.dataframe(df, hide_index=True, width="stretch", height=min(35 * len(df) + 38, 360))
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    st.caption(f"{len(df):,} rows" + (" (the first 1,000 kept)" if turn.get("truncated") else ""))
                    st.download_button("CSV", df.to_csv(index=False), file_name="medquery_answer.csv", mime="text/csv",
                                       key=f"csv_{i}", icon=":material/download:", type="tertiary")
        if turn.get("sql"):
            with tabs["SQL"]:
                st.code(pretty_sql(turn["sql"]), language="sql", wrap_lines=True)
                st.caption("A tested template, with the values from your question filled in."
                           if turn["kind"] == "template" else "A solved question's SQL, run as written.")
        with tabs["How it was matched"]:
            if turn.get("read_as"):
                st.markdown(f"Read as: **{plain(turn['read_as'])}**")
            for line in turn["steps"]:
                st.markdown(f"- {line}")
            st.caption("No AI was called for this answer, so it cost nothing.")
        if turn["kind"] in ("template", "example"):
            _feedback(turn)


# -------------------------------------------------------------- the chat --
def render(article_count: int | None):
    """Ask mode: the conversation on the left, New chat and recent questions on the right.
    Returns the conversation column, so the answer to a new question can go at its end."""
    ss = state()
    left, right = st.columns(list(COLUMNS), gap=COLUMN_GAP)
    with right:
        tools()
    with left:
        if not ss.chat:
            n = f"{article_count:,} " if article_count else ""
            st.markdown(f"Ask anything about the {n}articles in plain English. Answers are free: your question "
                        "is matched to tested queries and solved questions, and their SQL runs read-only on the "
                        "real data. No AI is called, and when nothing fits you get suggestions, not a guess.")
            st.caption("Try one of these:")
            cols = st.columns(2)
            for i, example in enumerate(EXAMPLES):
                cols[i % 2].button(example, key=f"example_{i}", width="stretch", wrap=True, on_click=queue,
                                   args=(example,))
        for i, turn in enumerate(ss.chat):
            show_turn(turn, i)
    return left


def _input_css() -> str:
    left, right = COLUMNS
    gap = {"small": "1rem", "medium": "2rem", "large": "4rem"}[COLUMN_GAP]
    return f"""<style>
/* the pinned input lines up with the conversation column */
[data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] {{ max-width: {PAGE_WIDTH}px; margin: 0 auto; }}
@media (min-width: 640px) {{
  [data-testid="stBottomBlockContainer"] [data-testid="stChatInput"] {{ width: calc(100% * {left} / {left + right} - {gap} / 2); }}
}}
</style>"""


def prompt_box(column) -> None:
    """The chat input pinned at the bottom, and answering whatever was asked."""
    ss = state()
    st.html(_input_css())
    prompt = st.chat_input("Ask about the articles", max_chars=500, key="chat_box")
    queued = ss.pop("queued", None)   # always taken, so a click is never left over for a later run
    prompt = (prompt or queued or "").strip()
    if prompt:
        _ask(ss, column, prompt)


def _ask(ss, column, question: str) -> None:
    uid, _, _ = session.current_user()
    with column, st.spinner("Finding a tested answer"):
        try:
            a = free_answer.answer(question, store=_store(), known=_knowledge(), run=safe_execute, greeting=greeting())
        except ReadOnlyNotConfigured as e:
            st.error(str(e))
            return
        except Exception as e:  # show it, and keep the app running
            st.error(f"Something went wrong: {type(e).__name__}: {e}")
            return
    telemetry_id = None
    try:
        telemetry_id = telemetry.record({
            "user_id": session.telemetry_key(uid), "thread_id": ss.thread_id, "question": question,
            "route": f"free:{a.kind}", "model": "none", "final_sql": a.sql, "ok": a.kind in ("template", "example"),
            "row_count": len(a.rows) if a.rows is not None else None, "llm_calls": 0, "cost_usd": 0,
            "seconds": a.seconds})
        if a.kind in ("template", "example", "none"):
            memory.remember_query(_store(), uid, question=question, sql=a.sql, answer=a.text,
                                  ok=a.kind in ("template", "example"))
    except Exception:
        pass   # the answer still shows; only the history and the thumbs are missing
    ss.chat.append({"question": question, "kind": a.kind, "text": a.text, "sql": a.sql, "rows": a.rows,
                    "columns": a.columns, "truncated": a.truncated, "matched": a.matched, "read_as": a.read_as,
                    "steps": a.steps, "suggestions": a.suggestions, "seconds": a.seconds,
                    "telemetry_id": telemetry_id})
    st.session_state.pop("recent", None)
    st.rerun()


# --------------------------------------------------------------- the panel --
def _recent(uid: str) -> list[dict] | None:
    ss = st.session_state
    if "recent" not in ss:
        try:
            ss.recent = memory.recent_queries(_store(), uid, 8)
        except Exception:
            return None
    return ss.recent


def tools() -> None:
    """The panel beside the conversation: New chat, recent questions, how answers work, next page."""
    ss = state()
    uid, _, guest = session.current_user()
    st.button("New chat", icon=":material/add_comment:", width="stretch", on_click=new_chat,
              disabled=not ss.chat, key="new_chat")
    st.markdown("**Recent questions**")
    recent = _recent(uid)
    if recent is None:
        st.caption("Your history can't be loaded right now.")
    elif not recent:
        st.caption("Your questions will show up here" + (", for this visit." if guest else "."))
    for i, r in enumerate(recent or []):
        st.button(r["question"], key=f"recent_{i}", type="tertiary", icon=":material/history:",
                  help=f"Ask again: {r['question']}", on_click=queue, args=(r["question"],))
    st.markdown("**How answers work**")
    st.caption(f"Free: no AI is called. Your question is matched to {len(TEMPLATES)} tested query templates and "
               f"{len(SOLVED)} solved questions, and the SQL runs read-only on the real data. When nothing fits, "
               "you get close questions instead of a guess.")
    st.divider()
    st.page_link("views/results.py", label="Next: see the results", icon=":material/arrow_forward:")
