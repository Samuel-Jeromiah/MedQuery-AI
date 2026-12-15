"""Offline tests for the Explore page's parts: answer cards, recent questions, article text and search filters."""
import pytest
from langgraph.store.memory import InMemoryStore
from streamlit.testing.v1 import AppTest

import queries
from agent import memory
from fakes import word_embed
from ui import chat
from ui.components import authors_line, plain, pubmed_markdown, pubmed_plain

ANSWERED = {
    "question": "How many reviews about melanoma since 2020?", "kind": "template", "matched": "topic_count",
    "text": "**71** reviews mainly about Melanoma (MeSH), from 2020 on.",
    "sql": "SELECT COUNT(*) AS articles FROM articles a WHERE a.kind = 'review'",
    "columns": ["articles"], "rows": [[71]], "truncated": False,
    "read_as": "reviews mainly about Melanoma (MeSH), from 2020 on",
    "steps": ["Tested template **topic_count**"], "suggestions": [], "seconds": 0.4, "telemetry_id": None,
}
NO_ANSWER = {"question": "How many articles are written in Japanese?", "kind": "none", "matched": None,
             "text": "No tested question fits this one, so there is no answer rather than a guess.",
             "sql": None, "columns": None, "rows": None, "truncated": False, "read_as": None,
             "steps": ["No template fits: these words weren't understood: “japanese”"],
             "suggestions": ["How many articles have authors from Japan?"], "seconds": 0.2, "telemetry_id": None}


def _card(turn):
    from ui import chat as card
    card.show_turn(turn, 0)


def test_an_answer_card_has_its_badges_and_tabs():
    at = AppTest.from_function(_card, args=(ANSWERED,)).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Table", "SQL", "How it was matched"]
    assert len(at.dataframe) == 1 and "COUNT(*)" in at.code[0].value
    badges = " ".join(m.value for m in at.markdown)
    assert "Tested template" in badges and "topic_count" in badges
    assert "No AI · \\$0" in badges                            # escaped, so it can't start a formula


def test_no_answer_offers_close_questions_instead():
    at = AppTest.from_function(_card, args=(NO_ANSWER,)).run()
    assert not at.exception
    assert [b.label for b in at.button] == ["How many articles have authors from Japan?"]
    assert not at.tabs and not at.dataframe


def test_recent_questions_are_newest_first_and_each_once():
    store = InMemoryStore(index={"dims": 64, "embed": word_embed, "fields": ["text"]})
    ns = memory.user_namespace("guest:abc", "queries")
    for i, (question, at) in enumerate([("count reviews", "2026-12-10T10:00:00+00:00"),
                                        ("top journals", "2026-12-10T11:00:00+00:00"),
                                        ("Count reviews ", "2026-12-10T12:00:00+00:00"),
                                        ("authors named Wang", "2026-12-10T13:00:00+00:00")]):
        store.put(ns, str(i), {"text": question, "sql": None, "answer": "", "ok": True, "at": at})
    recent = memory.recent_queries(store, "guest:abc", n=2)
    assert [r["question"] for r in recent] == ["authors named Wang", "Count reviews "]
    assert [r["question"] for r in memory.recent_queries(store, "guest:abc")] == [
        "authors named Wang", "Count reviews ", "top journals"]
    assert memory.recent_queries(store, "guest:nobody") == []


@pytest.mark.parametrize("authors, line", [
    ([], "No authors on file."),
    (["Chen, Ping", "Luo, Kui"], "Chen, Ping; Luo, Kui"),
    ([f"A{i}" for i in range(15)], "; ".join(f"A{i}" for i in range(12)) + "; and 3 more"),
])
def test_authors_line(authors, line):
    assert authors_line(authors) == line


def test_pubmed_text_keeps_its_meaning_and_loses_its_tags():
    raw = "<i>In vivo</i> CD8<sup>+</sup> T cells at 10<sup>6</sup>/mL, CO<sub>2</sub>, p < 0.05, $5 * 2"
    assert pubmed_plain(raw) == "In vivo CD8+ T cells at 10^6/mL, CO2, p < 0.05, $5 * 2"
    md = pubmed_markdown(raw)
    assert md.startswith("*In vivo*") and "\\$5" in md and "\\<" in md and "<sup>" not in md


def test_typed_text_cannot_become_markdown():
    assert plain("**bold** $x$ :red[hi]") == "\\*\\*bold\\*\\* \\$x\\$ \\:red\\[hi\\]"


def test_sql_is_laid_out_on_lines_or_left_as_it_ran():
    assert chat.pretty_sql("SELECT a.year FROM articles AS a WHERE a.year > 2020").splitlines()[0] == "SELECT"
    assert chat.pretty_sql("not ( sql") == "not ( sql"


def test_the_kind_filter_accepts_only_real_kinds():
    where, params = queries._search_filter(None, None, None, None, "review")
    assert "a.kind = :kind" in where and params == {"kind": "review"}
    assert queries._search_filter(None, None, None, None, "any") == ("", {})
    with pytest.raises(ValueError):
        queries._search_filter(None, None, None, None, "preprint")
