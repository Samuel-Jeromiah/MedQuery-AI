"""Practice questions for tuning the template router: never the gold set.

PRACTICE: one or more new questions per template, worded unlike the template phrasings and
unlike the gold questions. Topic questions use topics no phrasing mentions.
SHAPE_TRAPS: questions where the answer's shape decides the template (one total or one per
year, a count or a ranking, a total or a breakdown), with the template that should answer, or
None when no template fits and the agent should take the question.
"""
from __future__ import annotations

PRACTICE: list[tuple[str, str]] = [
    ("count_articles", "What is the total number of editorials in the collection?"),
    ("articles_per_year", "Give me the article count for every single year"),
    ("articles_by_kind", "How are the papers split across research, review, editorial and correction?"),
    ("top_journals", "Name the journals with the largest number of publications"),
    ("top_topics", "Which MeSH subjects are most often the main focus of papers?"),
    ("topic_count", "How many papers have macrophages as a main subject?"),
    ("topic_count", "How many papers are mainly about T cells?"),
    ("topic_per_year", "Show the yearly number of articles about the gut microbiome"),
    ("topic_per_year", "How many articles about lung cancer were published each year?"),
    ("topic_per_year", "Yearly number of articles about dendritic cells"),
    ("topic_articles", "Give me recent papers whose main topic is breast cancer"),
    ("mention_count", "How many abstracts mention cemiplimab?"),
    ("mention_search", "Show papers that mention tertiary lymphoid structures"),
    ("top_authors", "Which authors have written the largest number of papers?"),
    ("author_articles", "Show me what Jedd Wolchok has published"),
    ("article_details", "Give me the details for PMID 42880248"),
    ("affiliation_count", "How many articles involve researchers based in Italy?"),
    ("trial_counts", "How many trials are there in each clinical trial phase?"),
]

SHAPE_TRAPS: list[tuple[str | None, str]] = [
    ("count_articles", "How many research papers came out between 2010 and 2013?"),
    ("articles_per_year", "How many editorials appeared in each year from 2016 to 2020?"),
    ("topic_count", "How many papers have dendritic cells as their main subject?"),
    ("top_topics", "What are the 5 most common main subjects of 2021 papers?"),
    ("mention_count", "In how many papers does the word nanobody appear?"),
    (None, "In total, how many phase I trial reports are there?"),
    (None, "What share of the 2021 papers are reviews?"),
    (None, "How many papers have both NK cells and dendritic cells as main subjects?"),
]
