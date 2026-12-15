"""The 20-question gold set for Part 4 (execution accuracy).

Each question has SQL that answers it correctly, written by hand and checked
against the database (tests/test_live_knowledge.py). An answer counts as right
when its rows match the rows of the gold SQL; Part 4 defines the comparison.

The questions are unambiguous on purpose: exact years, exact counts to return,
no "recent" or "this year". 6 are easy, 8 medium and 6 hard. 8 of them should be
answered by a template: `template` names it and `template_values` are the
blanks it needs, which the tests use to check the template gives the gold rows.

The agent never sees this file. No seed example in src/agent/examples.py is
one of these questions, and a test keeps them from being near-copies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GoldQuestion:
    id: str
    question: str
    sql: str
    difficulty: str                                   # easy, medium or hard
    template: str | None = None                       # the template that should answer it, if any
    template_values: dict[str, Any] = field(default_factory=dict)


_MAIN_TOPIC = """FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id"""

_HAS_MAIN_TOPIC = """EXISTS (SELECT 1 FROM article_mesh am JOIN mesh_terms mt ON mt.id = am.mesh_id
              WHERE am.article_id = a.pmid AND am.is_major AND mt.term = '{}')"""

GOLD_SET: tuple[GoldQuestion, ...] = (
    # ---------------------------------------------------------------- easy --
    GoldQuestion(
        "G01", "How many articles in the database were published in 2020?",
        "SELECT COUNT(*) FROM articles WHERE year = 2020",
        "easy", "count_articles", {"year_from": 2020, "year_to": 2020},
    ),
    GoldQuestion(
        "G02", "How many articles are written in Japanese?",
        "SELECT COUNT(*) FROM articles WHERE language = 'jpn'",
        "easy",
    ),
    GoldQuestion(
        "G03", "How many review articles were published from 2015 through 2019?",
        "SELECT COUNT(*) FROM articles WHERE kind = 'review' AND year BETWEEN 2015 AND 2019",
        "easy", "count_articles", {"kind": "review", "year_from": 2015, "year_to": 2019},
    ),
    GoldQuestion(
        "G04", "How many articles have no abstract?",
        "SELECT COUNT(*) FROM articles WHERE abstract IS NULL",
        "easy",
    ),
    GoldQuestion(
        "G05", "How many articles have a free full text in PubMed Central?",
        "SELECT COUNT(*) FROM articles WHERE pmc_id IS NOT NULL",
        "easy",
    ),
    GoldQuestion(
        "G06", "How many articles use 'immunogenic cell death' as an author keyword, in any capitalization?",
        """SELECT COUNT(*) FROM articles a
WHERE EXISTS (SELECT 1 FROM unnest(a.keywords) AS k WHERE lower(k) = 'immunogenic cell death')""",
        "easy",
    ),
    # -------------------------------------------------------------- medium --
    GoldQuestion(
        "G07", "Which 5 journals have published the most articles? Give each journal's name and article count.",
        """SELECT j.name, COUNT(*) AS n
FROM articles a JOIN journals j ON j.id = a.journal_id
GROUP BY j.name ORDER BY n DESC, j.name LIMIT 5""",
        "medium", "top_journals", {"limit": 5},
    ),
    GoldQuestion(
        "G08", "How many articles have melanoma as a main MeSH topic?",
        f"SELECT COUNT(DISTINCT a.pmid) {_MAIN_TOPIC} WHERE mt.term = 'Melanoma'",
        "medium", "topic_count", {"term": "Melanoma"},
    ),
    GoldQuestion(
        "G09", "How many articles published in 2023 have PD-L1 as a main topic?",
        f"SELECT COUNT(DISTINCT a.pmid) {_MAIN_TOPIC} WHERE mt.term = 'B7-H1 Antigen' AND a.year = 2023",
        "medium", "topic_count", {"term": "B7-H1 Antigen", "year_from": 2023, "year_to": 2023},
    ),
    GoldQuestion(
        "G10", "What are the 10 most common main MeSH topics among review articles, and how many reviews has each?",
        f"""SELECT mt.term, COUNT(*) AS n {_MAIN_TOPIC}
WHERE a.kind = 'review'
GROUP BY mt.term ORDER BY n DESC, mt.term LIMIT 10""",
        "medium", "top_topics", {"kind": "review", "limit": 10},
    ),
    GoldQuestion(
        "G11", "How many articles report a clinical trial in people, of any phase, including randomized "
               "controlled trials but not trial protocols?",
        """SELECT COUNT(*) FROM articles
WHERE pub_types && ARRAY['Clinical Trial', 'Clinical Trial, Phase I', 'Clinical Trial, Phase II',
                         'Clinical Trial, Phase III', 'Clinical Trial, Phase IV', 'Randomized Controlled Trial',
                         'Controlled Clinical Trial', 'Pragmatic Clinical Trial', 'Equivalence Trial',
                         'Adaptive Clinical Trial']""",
        "medium",
    ),
    GoldQuestion(
        "G12", "How many articles have at least one author whose affiliation mentions Germany?",
        "SELECT COUNT(DISTINCT article_id) FROM article_authors WHERE affiliation ILIKE '%Germany%'",
        "medium", "affiliation_count", {"place": "Germany"},
    ),
    GoldQuestion(
        "G13", "How many articles have 'Melero, Ignacio', written exactly like that, as an author?",
        """SELECT COUNT(DISTINCT aa.article_id)
FROM article_authors aa JOIN authors au ON au.id = aa.author_id
WHERE au.full_name = 'Melero, Ignacio'""",
        "medium",
    ),
    GoldQuestion(
        "G14", "How many articles had nanoparticles as a main topic in each year from 2018 to 2024?",
        f"""SELECT a.year, COUNT(*) {_MAIN_TOPIC}
WHERE mt.term = 'Nanoparticles' AND a.year BETWEEN 2018 AND 2024
GROUP BY a.year ORDER BY a.year""",
        "medium", "topic_per_year", {"term": "Nanoparticles", "year_from": 2018, "year_to": 2024},
    ),
    # ---------------------------------------------------------------- hard --
    GoldQuestion(
        "G15", "Which 4 journals published the most reviews whose main topic is cancer vaccines? "
               "Give each journal and its number of such reviews.",
        f"""SELECT j.name, COUNT(*) AS n {_MAIN_TOPIC}
JOIN journals j ON j.id = a.journal_id
WHERE mt.term = 'Cancer Vaccines' AND a.kind = 'review'
GROUP BY j.name ORDER BY n DESC, j.name LIMIT 4""",
        "hard",
    ),
    GoldQuestion(
        "G16", "What percentage of the articles published in 2024 are reviews? Round to one decimal place.",
        "SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE kind = 'review') / COUNT(*), 1) FROM articles WHERE year = 2024",
        "hard",
    ),
    GoldQuestion(
        "G17", "How many articles have both PD-1 and CTLA-4 as main topics?",
        f"""SELECT COUNT(*) FROM articles a
WHERE {_HAS_MAIN_TOPIC.format('Programmed Cell Death 1 Receptor')}
  AND {_HAS_MAIN_TOPIC.format('CTLA-4 Antigen')}""",
        "hard",
    ),
    GoldQuestion(
        "G18", "Which 5 author names appear most often as the last author of an article, and how many times each?",
        """SELECT au.full_name, COUNT(*) AS n
FROM article_authors aa JOIN authors au ON au.id = aa.author_id
WHERE aa.position = (SELECT MAX(x.position) FROM article_authors x WHERE x.article_id = aa.article_id)
GROUP BY au.full_name ORDER BY n DESC, au.full_name LIMIT 5""",
        "hard",
    ),
    GoldQuestion(
        "G19", "Which 5 main MeSH topics gained the most articles from 2020 to 2025? "
               "Give each topic, its 2020 count, its 2025 count and the gain.",
        f"""SELECT mt.term,
       COUNT(*) FILTER (WHERE a.year = 2020) AS y2020,
       COUNT(*) FILTER (WHERE a.year = 2025) AS y2025,
       COUNT(*) FILTER (WHERE a.year = 2025) - COUNT(*) FILTER (WHERE a.year = 2020) AS gain
{_MAIN_TOPIC}
WHERE a.year IN (2020, 2025)
GROUP BY mt.term ORDER BY gain DESC, mt.term LIMIT 5""",
        "hard",
    ),
    GoldQuestion(
        "G20", "How many articles published in 2025 have a first author whose affiliation mentions China?",
        """SELECT COUNT(DISTINCT a.pmid)
FROM articles a JOIN article_authors aa ON aa.article_id = a.pmid
WHERE a.year = 2025 AND aa.position = 1 AND aa.affiliation ILIKE '%China%'""",
        "hard",
    ),
)

BY_ID: dict[str, GoldQuestion] = {g.id: g for g in GOLD_SET}
