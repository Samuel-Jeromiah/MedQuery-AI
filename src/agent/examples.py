"""Solved questions, shown to the SQL writer as hints.

Phase 3 stores them in the agent's vector store (fastembed bge-small-en-v1.5,
pgvector). find_examples() returns the 5 closest to a new question, and they go
into the SQL writer's prompt under "Similar solved questions". Unlike
templates, examples are never run as they are: they only show patterns.

Written by hand and run against the real database in the tests. None of them
is a gold-set question, and a test keeps them from being near-copies of one.
Thumbs-up answers from the app join them only after review (Phase 5).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    question: str
    sql: str


EXAMPLES: tuple[Example, ...] = (
    # --- finding MeSH names and topics
    Example("Which MeSH terms contain the word 'checkpoint'?",
            """SELECT term FROM mesh_terms WHERE term ILIKE '%checkpoint%' ORDER BY term"""),
    Example("List the 10 newest reviews mainly about breast cancer.",
            """SELECT a.pmid, a.title, a.year
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'Breast Neoplasms' AND a.kind = 'review'
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT 10"""),
    Example("How many articles mainly about dendritic cells are research and how many are reviews?",
            """SELECT a.kind, COUNT(*) AS articles
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'Dendritic Cells'
GROUP BY a.kind
ORDER BY articles DESC, a.kind"""),
    Example("How many articles mainly about oncolytic virotherapy appeared each year from 2010 to 2020, "
            "including years with none?",
            """SELECT y.year, COUNT(a.pmid) AS articles
FROM generate_series(2010, 2020) AS y(year)
LEFT JOIN articles a ON a.year = y.year AND EXISTS (
    SELECT 1 FROM article_mesh am JOIN mesh_terms mt ON mt.id = am.mesh_id
    WHERE am.article_id = a.pmid AND am.is_major AND mt.term = 'Oncolytic Virotherapy')
GROUP BY y.year
ORDER BY y.year"""),
    Example("Compare the yearly number of articles mainly about dendritic cells and about NK cells since 2016.",
            """SELECT a.year,
       COUNT(DISTINCT a.pmid) FILTER (WHERE mt.term = 'Dendritic Cells') AS dendritic_cells,
       COUNT(DISTINCT a.pmid) FILTER (WHERE mt.term = 'Killer Cells, Natural') AS nk_cells
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term IN ('Dendritic Cells', 'Killer Cells, Natural') AND a.year >= 2016
GROUP BY a.year
ORDER BY a.year"""),
    Example("What are the 5 most common main topics in the Journal for ImmunoTherapy of Cancer?",
            """SELECT mt.term AS topic, COUNT(*) AS articles
FROM articles a
JOIN journals j ON j.id = a.journal_id
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE j.name ILIKE 'journal for immunotherapy of cancer'
GROUP BY mt.term
ORDER BY articles DESC, mt.term
LIMIT 5"""),
    Example("In which year were the most articles mainly about COVID-19 published?",
            """SELECT a.year, COUNT(*) AS articles
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'COVID-19'
GROUP BY a.year
ORDER BY articles DESC, a.year
LIMIT 1"""),
    Example("How many 2021 articles were studies in mice?",
            """SELECT COUNT(DISTINCT a.pmid) AS articles
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'Mice' AND a.year = 2021"""),
    Example("How many articles have no MeSH terms, per year since 2022?",
            """SELECT a.year, COUNT(*) AS articles
FROM articles a
WHERE NOT EXISTS (SELECT 1 FROM article_mesh am WHERE am.article_id = a.pmid) AND a.year >= 2022
GROUP BY a.year
ORDER BY a.year"""),

    # --- words in the text, keywords, DOIs
    Example("How many articles mention pembrolizumab each year since 2015?",
            """SELECT a.year, COUNT(*) AS articles
FROM articles a
WHERE (a.title ILIKE '%pembrolizumab%' OR a.abstract ILIKE '%pembrolizumab%') AND a.year >= 2015
GROUP BY a.year
ORDER BY a.year"""),
    Example("How many 2023 articles mention tumor-infiltrating lymphocytes in the abstract?",
            """SELECT COUNT(*) AS articles
FROM articles a
WHERE a.year = 2023 AND a.abstract ILIKE '%tumor-infiltrating lymphocyte%'"""),
    Example("How many article titles mention CAR-T, written as CAR-T, CAR T or CART?",
            r"""SELECT COUNT(*) AS articles FROM articles a WHERE a.title ~* '\mCAR[- ]?T\M'"""),
    Example("What were the 10 most used author keywords in 2022 articles?",
            """SELECT lower(k) AS keyword, COUNT(DISTINCT a.pmid) AS articles
FROM articles a
CROSS JOIN LATERAL unnest(a.keywords) AS k
WHERE a.year = 2022
GROUP BY lower(k)
ORDER BY articles DESC, keyword
LIMIT 10"""),
    Example("Find the article with DOI 10.1038/s41591-019-0374-x.",
            """SELECT a.pmid, a.title, a.year, a.doi
FROM articles a
WHERE lower(a.doi) = lower('10.1038/s41591-019-0374-x')"""),

    # --- kinds and publication types
    Example("How many editorials, comments or letters were published each year since 2018?",
            """SELECT a.year, COUNT(*) AS editorials
FROM articles a
WHERE a.kind = 'editorial' AND a.year >= 2018
GROUP BY a.year
ORDER BY a.year"""),
    Example("How many phase II clinical trials were published each year since 2015?",
            """SELECT a.year, COUNT(*) AS trials
FROM articles a
WHERE 'Clinical Trial, Phase II' = ANY(a.pub_types) AND a.year >= 2015
GROUP BY a.year
ORDER BY a.year"""),
    Example("Show 5 recent case reports mainly about lung cancer.",
            """SELECT a.pmid, a.title, a.year
FROM articles a
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'Lung Neoplasms' AND 'Case Reports' = ANY(a.pub_types)
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT 5"""),
    Example("Which articles were later retracted?",
            """SELECT a.pmid, a.title, a.year
FROM articles a
WHERE 'Retracted Publication' = ANY(a.pub_types)
ORDER BY a.year DESC, a.pmid DESC
LIMIT 20"""),
    Example("How many NIH-funded articles were published per year since 2015?",
            """SELECT a.year, COUNT(*) AS articles
FROM articles a
WHERE a.pub_types && ARRAY['Research Support, N.I.H., Extramural', 'Research Support, N.I.H., Intramural']
  AND a.year >= 2015
GROUP BY a.year
ORDER BY a.year"""),

    # --- journals, years, months, percentages, rankings
    Example("How many articles appeared in Frontiers in Immunology?",
            """SELECT COUNT(*) AS articles
FROM articles a
JOIN journals j ON j.id = a.journal_id
WHERE j.name ILIKE 'frontiers in immunology'"""),
    Example("How many different journals published an article in 2025?",
            """SELECT COUNT(DISTINCT a.journal_id) AS journals FROM articles a WHERE a.year = 2025"""),
    Example("For each year from 2019 to 2024, which journal published the most articles?",
            """WITH ranked AS (
    SELECT a.year, j.name AS journal, COUNT(*) AS articles,
           ROW_NUMBER() OVER (PARTITION BY a.year ORDER BY COUNT(*) DESC, j.name) AS rn
    FROM articles a
    JOIN journals j ON j.id = a.journal_id
    WHERE a.year BETWEEN 2019 AND 2024
    GROUP BY a.year, j.name
)
SELECT year, journal, articles FROM ranked WHERE rn = 1 ORDER BY year"""),
    Example("How many articles were published in each month of 2024?",
            """SELECT CAST(date_trunc('month', a.pub_date) AS date) AS month, COUNT(*) AS articles
FROM articles a
WHERE a.year = 2024
GROUP BY 1
ORDER BY 1"""),
    Example("What share of each year's articles since 2018 has a free full text?",
            """SELECT a.year, COUNT(*) AS articles, COUNT(a.pmc_id) AS free_full_text,
       ROUND(100.0 * COUNT(a.pmc_id) / COUNT(*), 1) AS pct_free
FROM articles a
WHERE a.year >= 2018
GROUP BY a.year
ORDER BY a.year"""),
    Example("How many articles are not in English, by language?",
            """SELECT a.language, COUNT(*) AS articles
FROM articles a
WHERE a.language <> 'eng'
GROUP BY a.language
ORDER BY articles DESC, a.language"""),

    # --- authors and affiliations
    Example("List the articles by Laurence Zitvogel, newest first.",
            """SELECT a.pmid, a.title, a.year, au.full_name AS author
FROM authors au
JOIN article_authors aa ON aa.author_id = au.id
JOIN articles a ON a.pmid = aa.article_id
WHERE au.full_name ILIKE 'Zitvogel, L%'
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT 20"""),
    Example("How many articles have 'Liu, Yang' as the first author?",
            """SELECT COUNT(*) AS articles
FROM article_authors aa
JOIN authors au ON au.id = aa.author_id
WHERE au.full_name = 'Liu, Yang' AND aa.position = 1"""),
    Example("How many articles have exactly one author?",
            """SELECT COUNT(*) AS articles
FROM (SELECT article_id FROM article_authors GROUP BY article_id HAVING COUNT(*) = 1) AS single_author"""),
    Example("Which 5 articles have the most authors?",
            """SELECT a.pmid, a.title, COUNT(*) AS authors
FROM articles a
JOIN article_authors aa ON aa.article_id = a.pmid
GROUP BY a.pmid, a.title
ORDER BY authors DESC, a.pmid
LIMIT 5"""),
    Example("What is the average number of authors per article in each year since 2015?",
            """SELECT a.year, ROUND(AVG(n.authors), 2) AS avg_authors
FROM articles a
JOIN (SELECT article_id, COUNT(*) AS authors FROM article_authors GROUP BY article_id) AS n
  ON n.article_id = a.pmid
WHERE a.year >= 2015
GROUP BY a.year
ORDER BY a.year"""),
    Example("Compare how many articles have an author from China, from the USA and from Japan.",
            """SELECT
    COUNT(DISTINCT aa.article_id) FILTER (WHERE aa.affiliation ILIKE '%China%') AS china,
    COUNT(DISTINCT aa.article_id) FILTER (
        WHERE aa.affiliation ILIKE '%USA%' OR aa.affiliation ILIKE '%United States%') AS usa,
    COUNT(DISTINCT aa.article_id) FILTER (WHERE aa.affiliation ILIKE '%Japan%') AS japan
FROM article_authors aa"""),
)
