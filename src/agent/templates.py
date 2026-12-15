"""Tested SQL recipes with blanks, for the questions people ask most.

Phase 3's router embeds each template's phrasings, finds the template closest
to a question, and asks Claude Haiku whether it really fits and what goes in
the blanks. bind() then checks those values, and the SQL runs through
safe_execute() with them as bound parameters. If no template fits, the
supervisor agent takes over.

Every template is checked by the SQL guard and run against the real database
in the tests, and the ones that answer gold questions must match the gold SQL.

The three topic templates share the same four example topics on purpose: then a
question's topic matches all three equally, and its shape (a count, a yearly
trend or a list) decides which one fits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent.catalog import CLINICAL_TRIAL_TYPES

KINDS = ("any", "research", "review", "editorial", "correction")
YEAR_MIN, YEAR_MAX = 1900, 2100
_PLACEHOLDER = re.compile(r"(?<![:\w]):([a-z_]+)\b")


@dataclass(frozen=True)
class Param:
    name: str
    type: str                        # "string" or "integer"
    description: str
    default: Any = None              # None: the question has to supply it
    choices: tuple[str, ...] = ()
    minimum: int | None = None
    maximum: int | None = None
    mesh_term: bool = False          # must be an existing MeSH term: the router checks before running
    sample: Any = None               # a realistic value for a required blank, used in the tests

    @property
    def required(self) -> bool:
        return self.default is None


@dataclass(frozen=True)
class Template:
    id: str
    family: str                      # same answer shape, different filter: the router offers a whole family
    description: str                 # what it answers and what it doesn't: Haiku reads this to confirm a fit
    phrasings: tuple[str, ...]       # typical questions it answers, embedded for the router
    sql: str
    params: tuple[Param, ...] = ()

    @property
    def placeholders(self) -> set[str]:
        return set(_PLACEHOLDER.findall(self.sql))

    def bind(self, values: dict[str, Any] | None = None) -> dict[str, Any]:
        """Check the values for the blanks and add defaults. Raises ValueError saying what's wrong."""
        values = dict(values or {})
        unknown = set(values) - {p.name for p in self.params}
        if unknown:
            raise ValueError(f"unknown blanks: {', '.join(sorted(unknown))}")
        bound: dict[str, Any] = {}
        for p in self.params:
            value = values.get(p.name)
            if value is None or value == "":
                if p.required:
                    raise ValueError(f"{p.name} is required")
                value = p.default
            bound[p.name] = _check(p, value)
        if bound.get("year_from", YEAR_MIN) > bound.get("year_to", YEAR_MAX):
            raise ValueError("year_from is after year_to")
        return bound

    def sample_values(self) -> dict[str, Any]:
        """Defaults plus the sample for each required blank: a valid filling, for tests."""
        return self.bind({p.name: p.sample for p in self.params if p.required})

    def display_sql(self, values: dict[str, Any]) -> str:
        """The SQL with the values written in, to show people. Never run this text: the values
        are bound as parameters when the template runs."""
        def literal(m: re.Match) -> str:
            v = values[m.group(1)]
            return str(v) if isinstance(v, int) else "'" + str(v).replace("'", "''") + "'"
        return _PLACEHOLDER.sub(literal, self.sql)


def _check(p: Param, value: Any) -> Any:
    if p.type == "integer":
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{p.name} must be a whole number")
        if (p.minimum is not None and value < p.minimum) or (p.maximum is not None and value > p.maximum):
            raise ValueError(f"{p.name} must be from {p.minimum} to {p.maximum}")
        return value
    if not isinstance(value, str):
        raise ValueError(f"{p.name} must be text")
    value = value.strip()
    if not value or len(value) > 200:
        raise ValueError(f"{p.name} must be 1 to 200 characters")
    if p.choices and value not in p.choices:
        raise ValueError(f"{p.name} must be one of: {', '.join(p.choices)}")
    return value


# ------------------------------------------------------------ shared blanks --
def _years(first: int = YEAR_MIN, last: int = YEAR_MAX) -> tuple[Param, Param]:
    return (
        Param("year_from", "integer", "First publication year to include.", first, minimum=YEAR_MIN, maximum=YEAR_MAX),
        Param("year_to", "integer", "Last publication year to include.", last, minimum=YEAR_MIN, maximum=YEAR_MAX),
    )


def _limit(default: int) -> Param:
    return Param("limit", "integer", "How many rows to show.", default, minimum=1, maximum=100)


_KIND = Param("kind", "string", "Only articles of this kind, or 'any'.", "any", choices=KINDS)


def _term(sample: str) -> Param:
    return Param("term", "string", "The exact MeSH term for the topic, taken from the glossary "
                 "(PD-L1 is 'B7-H1 Antigen', CAR-T cells are 'Receptors, Chimeric Antigen').",
                 mesh_term=True, sample=sample)


_IS_KIND = "(:kind = 'any' OR a.kind = :kind)"
_IN_YEARS = "a.year BETWEEN :year_from AND :year_to"
_MAIN_TOPIC = """JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major
JOIN mesh_terms mt ON mt.id = am.mesh_id"""
# Zero-fills a "counts(year, articles)" CTE between its first and last year.
_ZERO_FILL = """SELECT y.year, COALESCE(c.articles, 0) AS articles
FROM generate_series((SELECT MIN(year) FROM counts), (SELECT MAX(year) FROM counts)) AS y(year)
LEFT JOIN counts c ON c.year = y.year
ORDER BY y.year"""

TEMPLATES: tuple[Template, ...] = (
    Template(
        "count_articles", "count",
        "How many articles there are, optionally only one kind (research, review, editorial, "
        "correction) and only a range of years. Returns one number. Not for questions about a "
        "topic, author, journal, country, language or words in the text.",
        ("How many articles are in the database?",
         "How many reviews do we have?",
         "Count the research articles from 2010 to 2014",
         "How many papers came out in 2021?"),
        f"""SELECT COUNT(*) AS articles
FROM articles a
WHERE {_IS_KIND}
  AND {_IN_YEARS}""",
        (_KIND, *_years()),
    ),
    Template(
        "articles_per_year", "per_year",
        "Number of articles in each year, optionally only one kind and a range of years. Years "
        "with no articles show 0. Not for a topic, author, journal or country.",
        ("How many articles were published each year?",
         "Show the number of reviews per year",
         "Yearly article counts since 2010",
         "How has the number of publications grown over time?"),
        f"""WITH counts AS (
    SELECT a.year, COUNT(*) AS articles
    FROM articles a
    WHERE {_IS_KIND}
      AND {_IN_YEARS}
    GROUP BY a.year
)
{_ZERO_FILL}""",
        (_KIND, *_years()),
    ),
    Template(
        "articles_by_kind", "breakdown",
        "How many articles of each kind (research, review, editorial, correction), optionally in a "
        "range of years. Returns one row per kind. Not for percentages or a single kind's count.",
        ("How many articles of each kind are there?",
         "Break the articles down into research, reviews, editorials and corrections",
         "How many reviews versus original research papers are there?",
         "Article types in 2021"),
        f"""SELECT a.kind, COUNT(*) AS articles
FROM articles a
WHERE {_IN_YEARS}
GROUP BY a.kind
ORDER BY articles DESC, a.kind""",
        _years(),
    ),
    Template(
        "top_journals", "ranking",
        "The journals with the most articles, optionally only one kind of article and a range of "
        "years. Returns journal and count. Not for a topic, author or country.",
        ("Which journals publish the most articles?",
         "Top 10 journals by number of papers",
         "Which journals published the most reviews in 2021?",
         "Where does most cancer immunotherapy research get published?"),
        f"""SELECT j.name AS journal, COUNT(*) AS articles
FROM articles a
JOIN journals j ON j.id = a.journal_id
WHERE {_IS_KIND}
  AND {_IN_YEARS}
GROUP BY j.name
ORDER BY articles DESC, j.name
LIMIT :limit""",
        (_limit(10), _KIND, *_years()),
    ),
    Template(
        "top_topics", "ranking",
        "The most common main topics (MeSH terms), optionally only one kind of article and a range "
        "of years. Returns topic and count. Not for one topic's own count, or for a journal or author.",
        ("What are the most common topics?",
         "Top MeSH main topics",
         "Which subjects come up most in reviews?",
         "Most frequent research themes since 2021"),
        f"""SELECT mt.term AS topic, COUNT(*) AS articles
FROM articles a
{_MAIN_TOPIC}
WHERE {_IS_KIND}
  AND {_IN_YEARS}
GROUP BY mt.term
ORDER BY articles DESC, mt.term
LIMIT :limit""",
        (_limit(10), _KIND, *_years()),
    ),
    Template(
        "topic_count", "count",
        "How many articles have one topic as a main topic (one MeSH term), optionally only one kind "
        "and a range of years. Returns one number. Not for two topics together, or words in the text.",
        ("How many articles are about the gut microbiome?",
         "Number of reviews on CAR-T cells",
         "How many papers on NK cells came out in 2021?",
         "How many studies focus on glioblastoma?"),
        f"""SELECT COUNT(*) AS articles
FROM articles a
{_MAIN_TOPIC}
WHERE mt.term = :term
  AND {_IS_KIND}
  AND {_IN_YEARS}""",
        (_term("Dendritic Cells"), _KIND, *_years()),
    ),
    Template(
        "topic_per_year", "per_year",
        "Number of articles per year with one topic as a main topic (one MeSH term), optionally in "
        "a range of years. Years with none show 0. Not for comparing two topics.",
        ("How many articles about the gut microbiome came out each year?",
         "Articles on CAR-T cells per year",
         "Yearly trend for NK cell papers since 2010",
         "How has research on glioblastoma changed over the years?"),
        f"""WITH counts AS (
    SELECT a.year, COUNT(*) AS articles
    FROM articles a
    {_MAIN_TOPIC.replace(chr(10), chr(10) + '    ')}
    WHERE mt.term = :term
      AND {_IN_YEARS}
    GROUP BY a.year
)
{_ZERO_FILL}""",
        (_term("Immune Checkpoint Inhibitors"), *_years()),
    ),
    Template(
        "topic_articles", "list",
        "Lists the newest articles with one topic as a main topic (one MeSH term), optionally only "
        "one kind (for example reviews). Returns pmid, title, year and journal.",
        ("List articles about the gut microbiome",
         "Show me recent reviews on CAR-T cells",
         "Find papers mainly about NK cells",
         "The latest 5 articles on glioblastoma"),
        f"""SELECT a.pmid, a.title, a.year, j.name AS journal
FROM articles a
{_MAIN_TOPIC}
LEFT JOIN journals j ON j.id = a.journal_id
WHERE mt.term = :term
  AND {_IS_KIND}
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT :limit""",
        (_term("Oncolytic Virotherapy"), _KIND, _limit(20)),
    ),
    Template(
        "mention_count", "count",
        "How many articles mention some words in the title or abstract, optionally in a range of "
        "years. For drugs and phrases that are not MeSH terms. Returns one number.",
        ("How many articles mention pembrolizumab?",
         "How many papers talk about cytokine release syndrome?",
         "Count the articles that mention machine learning",
         "How often has atezolizumab come up since 2020?"),
        f"""SELECT COUNT(*) AS articles
FROM articles a
WHERE (a.title ILIKE '%' || :words || '%' OR a.abstract ILIKE '%' || :words || '%')
  AND {_IN_YEARS}""",
        (Param("words", "string", "The word or phrase to look for, as it would appear in the text.",
               sample="pembrolizumab"), *_years()),
    ),
    Template(
        "mention_search", "list",
        "Lists the newest articles that mention some words in the title or abstract. Returns pmid, "
        "title, year and journal.",
        ("Find articles that mention pembrolizumab",
         "Search for papers mentioning neoantigens",
         "Show articles with cytokine release syndrome in the abstract",
         "Which articles talk about durvalumab?"),
        """SELECT a.pmid, a.title, a.year, j.name AS journal
FROM articles a
LEFT JOIN journals j ON j.id = a.journal_id
WHERE a.title ILIKE '%' || :words || '%' OR a.abstract ILIKE '%' || :words || '%'
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT :limit""",
        (Param("words", "string", "The word or phrase to look for, as it would appear in the text.",
               sample="neoantigen"), _limit(20)),
    ),
    Template(
        "top_authors", "ranking",
        "The author names with the most articles, optionally in a range of years. Returns author "
        "and count. One name can be several people. Not for first or last authors.",
        ("Who are the most prolific authors?",
         "Top 10 authors by number of articles",
         "Which authors published the most since 2020?",
         "Most frequent author names in this field"),
        f"""SELECT au.full_name AS author, COUNT(*) AS articles
FROM article_authors aa
JOIN authors au ON au.id = aa.author_id
JOIN articles a ON a.pmid = aa.article_id
WHERE {_IN_YEARS}
GROUP BY au.full_name
ORDER BY articles DESC, au.full_name
LIMIT :limit""",
        (_limit(10), *_years()),
    ),
    Template(
        "author_articles", "list",
        "Lists the newest articles by an author, matching names that start with what is given. "
        "Returns pmid, title, year, the matched name, byline position and journal.",
        ("Show articles by Carl June",
         "What has Laurence Zitvogel published?",
         "List the papers by Rosenberg, Steven A",
         "Find the publications of Antoni Ribas"),
        """SELECT a.pmid, a.title, a.year, au.full_name AS author, aa.position, j.name AS journal
FROM authors au
JOIN article_authors aa ON aa.author_id = au.id
JOIN articles a ON a.pmid = aa.article_id
LEFT JOIN journals j ON j.id = a.journal_id
WHERE au.full_name ILIKE (:name || '%')
ORDER BY a.pub_date DESC, a.pmid DESC
LIMIT :limit""",
        (Param("name", "string", "The author as 'Last, First' (Carl June is 'June, Carl'), or only 'Last'.",
               sample="Zitvogel, Laurence"), _limit(20)),
    ),
    Template(
        "article_details", "details",
        "Everything about one article, given its PubMed ID (PMID): title, year, kind, journal, DOI, "
        "PMC id, authors in order, main topics and abstract.",
        ("Tell me about PMID 30833750",
         "Show the details of article 39175122",
         "Who wrote PMID 38923737 and what is it about?",
         "What is article 35971846?"),
        """SELECT a.pmid, a.title, a.year, a.kind, j.name AS journal, a.doi, a.pmc_id,
       (SELECT string_agg(au.full_name, '; ' ORDER BY aa.position)
          FROM article_authors aa JOIN authors au ON au.id = aa.author_id
         WHERE aa.article_id = a.pmid) AS authors,
       (SELECT string_agg(mt.term, '; ' ORDER BY mt.term)
          FROM article_mesh am JOIN mesh_terms mt ON mt.id = am.mesh_id
         WHERE am.article_id = a.pmid AND am.is_major) AS main_topics,
       a.abstract
FROM articles a
LEFT JOIN journals j ON j.id = a.journal_id
WHERE a.pmid = :pmid""",
        (Param("pmid", "integer", "The PubMed ID.", minimum=1, sample=30833750),),
    ),
    Template(
        "affiliation_count", "count",
        "How many articles have at least one author whose affiliation mentions a place or "
        "institution (a country, city, university or hospital), optionally in a range of years. "
        "Returns one number. Approximate, because affiliations are free text.",
        ("How many articles have authors from Japan?",
         "How many papers come from Harvard?",
         "Number of articles with an author in France since 2020",
         "How many studies involve MD Anderson?"),
        f"""SELECT COUNT(DISTINCT aa.article_id) AS articles
FROM article_authors aa
JOIN articles a ON a.pmid = aa.article_id
WHERE aa.affiliation ILIKE '%' || :place || '%'
  AND {_IN_YEARS}""",
        (Param("place", "string", "The place as written in addresses, such as 'Japan', 'Harvard' or "
               "'MD Anderson'. For the United States, 'USA' is the most common form.",
               sample="Japan"), *_years()),
    ),
    Template(
        "trial_counts", "breakdown",
        "How many clinical trial reports there are of each type (phase I, II, III, randomized "
        "controlled...), optionally in a range of years. Returns one row per type. Not for a single total.",
        ("How many clinical trials of each phase are there?",
         "Break the clinical trial articles down by phase",
         "How many phase I and phase II trials came out since 2016?",
         "Count the randomized controlled trials and other trial types"),
        f"""SELECT t.trial_type, COUNT(*) AS articles
FROM articles a
CROSS JOIN LATERAL unnest(a.pub_types) AS t(trial_type)
WHERE t.trial_type IN ({', '.join(f"'{x}'" for x in CLINICAL_TRIAL_TYPES)})
  AND {_IN_YEARS}
GROUP BY t.trial_type
ORDER BY articles DESC, t.trial_type""",
        _years(),
    ),
)

BY_ID: dict[str, Template] = {t.id: t for t in TEMPLATES}
