"""Offline tests for free answers: the rules that read a question, pick a template, and refuse
rather than guess. No AI, no database: a fake store and a fake query runner."""
from types import SimpleNamespace

import pandas as pd
import pytest
from langgraph.store.memory import InMemoryStore

import free_answer as fa
from agent import memory
from agent.examples import EXAMPLES
from agent.templates import TEMPLATES
from fakes import word_embed

MESH = ["Melanoma", "Receptors, Chimeric Antigen", "Killer Cells, Natural", "Glioblastoma", "Germany",
        "Gastrointestinal Microbiome", "B7-H1 Antigen", "Breast Neoplasms", "Lung Neoplasms", "Nanoparticles",
        "Programmed Cell Death 1 Receptor", "CTLA-4 Antigen", "Dendritic Cells", "Immunotherapy", "Humans"]
JOURNALS = ["Frontiers in Immunology", "Journal for ImmunoTherapy of Cancer", "Cancers", "Nature"]
KNOWN = fa.knowledge(MESH, JOURNALS)


def choose(question):
    chosen = fa._choose(question, KNOWN)
    return chosen if isinstance(chosen, str) else (chosen[0].id, {k: v for k, v in chosen[1].items()})


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.id)
def test_every_template_phrasing_gets_its_own_template(template):
    for phrasing in template.phrasings:
        picked = choose(phrasing)
        assert not isinstance(picked, str) and picked[0] == template.id, (phrasing, picked)


@pytest.mark.parametrize("question, template, values", [
    ("What are the most common main topics in reviews since 2022?", "top_topics",
     {"kind": "review", "year_from": 2022, "limit": 10}),
    ("How many articles about CAR-T cells came out each year since 2015?", "topic_per_year",
     {"term": "Receptors, Chimeric Antigen", "year_from": 2015}),
    ("How many articles mention pembrolizumab since 2018?", "mention_count", {"words": "pembrolizumab"}),
    ("Show the newest articles by Laurence Zitvogel", "author_articles", {"name": "Zitvogel, Laurence"}),
    ("papers by carl june", "author_articles", {"name": "June, Carl"}),
    ("How many reviews about melanoma since 2020?", "topic_count", {"term": "Melanoma", "kind": "review"}),
    ("List 5 recent reviews on NK cells", "topic_articles", {"term": "Killer Cells, Natural", "limit": 5}),
    ("PD-L1 articles per year from 2018 to 2020", "topic_per_year", {"year_from": 2018, "year_to": 2020}),
    ("How many articles from Germany?", "affiliation_count", {"place": "Germany"}),
    ("How many articles have authors from japan since 2020?", "affiliation_count", {"place": "Japan"}),
    ("How many articles have at least one author whose affiliation mentions Germany?", "affiliation_count",
     {"place": "Germany"}),
    ("How Many Articles Mention Pembrolizumab?", "mention_count", {"words": "Pembrolizumab"}),
    ("Which 5 journals have published the most articles? Give each journal's name and article count.",
     "top_journals", {"limit": 5}),
    ("melanoma", "topic_articles", {"term": "Melanoma"}),
])
def test_questions_get_the_right_template_and_values(question, template, values):
    picked = choose(question)
    assert not isinstance(picked, str), picked
    assert picked[0] == template
    assert values.items() <= picked[1].items()


@pytest.mark.parametrize("question, why", [
    ("How many articles are written in Japanese?", "weren't understood"),
    ("What's the best treatment for melanoma?", "weren't understood"),
    ("How many articles mention pembrolizumab in melanoma?", "a topic as well as"),
    ("Which 4 journals publish the most articles mainly about CAR-T cells?", "ranking for one topic"),
    ("How many reviews appeared in Frontiers in Immunology?", "names a journal"),
    ("What are the 5 most common main topics in the Journal for ImmunoTherapy of Cancer?", "names a journal"),
    ("How many articles have both PD-1 and CTLA-4 as main topics?", "more than one topic"),
    ("How many articles published in 2025 have a first author whose affiliation mentions China?", "byline"),
    ("For each year from 2019 to 2024, which journal published the most articles?", "two kinds of answer"),
    ("How many articles mainly about dendritic cells are research and how many are reviews?", "more than one"),
    ("Which 5 articles have the most authors?", "ranks articles"),
    ("How many phase II clinical trials were published each year since 2015?", "two kinds of answer"),
    ("How many articles in 2023 and 2024?", "more than one year"),
    ("How many articles mention pembrolizumab each year since 2018?", "per year for words to look for"),
])
def test_questions_it_cannot_fully_answer_are_refused(question, why):
    picked = choose(question)
    assert isinstance(picked, str) and why in picked, picked


@pytest.mark.parametrize("text, chat", [("hi how are you doing today", True), ("what can you do?", True),
                                        ("Thanks!", True), ("How many articles are there?", False),
                                        ("hi, how many reviews?", False)])
def test_small_talk(text, chat):
    assert fa.is_small_talk(text) is chat


@pytest.mark.parametrize("text, years", [
    ("since 2018", (2018, None)), ("after 2018", (2019, None)), ("before 2018", (None, 2017)),
    ("from 2015 to 2019", (2015, 2019)), ("between 2019 and 2015", (2015, 2019)), ("in 2021", (2021, 2021)),
    ("2015-2025", (2015, 2025)), ("no years here", (None, None)), ("in 2020 and 2021", None)])
def test_years(text, years):
    assert fa.years(text) == years


def test_kinds_limits_and_names():
    assert fa.kinds("how many reviews") == {"review"}
    assert fa.kinds("original research papers") == {"research"}
    assert fa.kinds("cancer immunotherapy research") == set()
    assert fa.limit("the top five journals") == 5 and fa.limit("2021 articles") is None
    assert fa.author("List the papers by Rosenberg, Steven A")[0] == "Rosenberg, Steven A"
    assert fa.author("articles by year") is None
    assert fa.pmid("Tell me about PMID 30833750") == (30833750, "PMID 30833750")
    assert fa.place("articles from Japan") is None                  # no word about authors: not a place
    assert fa.words("Show articles with cytokine release syndrome in the abstract")[0] == "cytokine release syndrome"


def test_topics_take_the_longest_name_and_the_glossary():
    names = [t for t, _ in fa.topics("CAR-T cells in non-small cell lung cancer", fa.knowledge(
        MESH + ["Carcinoma, Non-Small-Cell Lung"], []))]
    assert names == ["Carcinoma, Non-Small-Cell Lung", "Receptors, Chimeric Antigen"]
    assert fa.topics("articles in humans", KNOWN) == []             # generic words are not topics


# -------------------------------------------------------------- whole answers --
@pytest.fixture
def store():
    s = InMemoryStore(index={"dims": 64, "embed": word_embed, "fields": ["text"]})
    memory.load_knowledge(s)
    return s


def fake_run(columns, rows):
    calls = []

    def run(sql, params):
        calls.append((sql, params))
        return SimpleNamespace(ok=True, df=pd.DataFrame(rows, columns=columns), truncated=False, error=None)
    return run, calls


def test_a_template_answer_says_what_it_read_and_shows_the_sql(store):
    run, calls = fake_run(["articles"], [[71]])
    a = fa.answer("How many reviews about melanoma since 2020?", store=store, known=KNOWN, run=run)
    assert a.kind == "template" and a.matched == "topic_count"
    assert a.read_as == "reviews mainly about Melanoma (MeSH), from 2020 on"
    assert a.text.startswith("**71** reviews mainly about Melanoma")
    assert "'Melanoma'" in a.sql and calls[0][1]["term"] == "Melanoma"


def test_a_solved_question_answers_only_itself(store):
    solved = EXAMPLES[9].question            # "How many articles mention pembrolizumab each year since 2015?"
    run, calls = fake_run(["year", "articles"], [[2015, 3]])
    a = fa.answer(solved, store=store, known=KNOWN, run=run)
    assert a.kind == "example" and a.matched == solved and calls[0] == (EXAMPLES[9].sql, None)
    b = fa.answer(solved.replace("2015", "2018"), store=store, known=KNOWN, run=run)
    assert b.kind == "none" and solved in b.suggestions          # same question, other years: offered, not run


def test_no_answer_offers_close_questions(store):
    run, calls = fake_run([], [])
    a = fa.answer("How many articles are written in Japanese?", store=store, known=KNOWN, run=run)
    assert a.kind == "none" and not calls and len(a.suggestions) == fa.SUGGESTIONS
    assert "japanese" in a.steps[0]


def test_small_talk_needs_no_query(store):
    run, calls = fake_run([], [])
    a = fa.answer("hello there", store=store, known=KNOWN, run=run, greeting="Hi!")
    assert (a.kind, a.text, calls) == ("small_talk", "Hi!", [])
