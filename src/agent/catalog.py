"""What the agent knows about the database: the 6 PubMed tables, PubMed's own
vocabulary (MeSH), and the rules for writing correct SQL over them.

Written by hand from the real data (Neon, December 2026: 27,597 articles).
tests/test_live_knowledge.py checks it against the database, so it can't drift.

Phase 3 reads it:
- select_tables() shows table_summaries() and picks the tables a question needs.
- get_schema(tables) gives the SQL writer render_schema(tables).
- The SQL writer's instructions include render_rules(): RULES and GLOSSARY.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    type: str                        # as PostgreSQL's format_type() writes it
    meaning: str
    examples: tuple[str, ...] = ()   # real values (the live test checks they exist)
    internal: bool = False           # loader bookkeeping: left out of the schema the model sees


@dataclass(frozen=True)
class Table:
    name: str
    summary: str                     # one line, used to pick tables
    columns: tuple[Column, ...]
    joins: tuple[str, ...] = ()


@dataclass(frozen=True)
class Synonym:
    said: str                        # how people say it
    mesh: tuple[str, ...]            # the MeSH term(s) to use
    note: str = ""


TABLES: dict[str, Table] = {t.name: t for t in (
    Table(
        "articles",
        "One row per PubMed article: title, abstract, year, journal, kind (research, review...), "
        "publication types, author keywords, language, DOI and free-full-text id.",
        (
            Column("pmid", "bigint", "PubMed ID, the primary key. The article's page is https://pubmed.ncbi.nlm.nih.gov/<pmid>/."),
            Column("title", "text", "Title. Search it with ILIKE; a trigram index keeps that fast."),
            Column("abstract", "text", "Abstract, NULL for about 1,000 articles. Labelled parts are joined as 'BACKGROUND: ... RESULTS: ...'."),
            Column("year", "integer", "Publication year of the journal issue, never NULL. Use it for every question about years."),
            Column("journal_id", "integer", "The journal, see journals."),
            Column("kind", "text", "research, review, editorial or correction, worked out from pub_types (see the rules).",
                   ("research", "review", "editorial", "correction")),
            Column("pub_types", "text[]", "PubMed publication types, several per article. Test one with 'Review' = ANY(a.pub_types).",
                   ("Journal Article", "Review", "Clinical Trial, Phase I", "Randomized Controlled Trial",
                    "Case Reports", "Meta-Analysis", "Retracted Publication", "Preprint")),
            Column("pub_date", "date", "Publication date. When PubMed gives only the year or the month, the rest is set "
                   "to 1, so use it only for questions about months, and call those counts approximate."),
            Column("doi", "text", "DOI such as 10.1038/s41591-019-0374-x, NULL for about 800 articles. Compare with lower()."),
            Column("pmc_id", "text", "PubMed Central ID such as PMC7175920. NOT NULL means a free full text exists (about 59% of articles)."),
            Column("keywords", "text[]", "Keywords chosen by the authors, as they typed them (mixed case). Empty for about 30% of articles.",
                   ("cancer immunotherapy", "tumor microenvironment", "PD-L1", "immunogenic cell death")),
            Column("language", "text", "Three-letter language code: 'eng' for 99% of articles.",
                   ("eng", "jpn", "chi", "fre", "ger")),
            Column("record_hash", "text", "Loader fingerprint.", internal=True),
            Column("created_at", "timestamp with time zone", "When the loader first saved the row.", internal=True),
            Column("updated_at", "timestamp with time zone", "When the loader last changed the row.", internal=True),
        ),
        ("articles.journal_id = journals.id",),
    ),
    Table(
        "journals",
        "Journal names (about 2,400), as PubMed writes them.",
        (
            Column("id", "integer", "Primary key."),
            Column("name", "text", "PubMed's journal title, mostly lowercase after the first word. Match it with ILIKE.",
                   ("Frontiers in immunology", "Journal for immunotherapy of cancer",
                    "Cancer immunology, immunotherapy : CII", "Oncoimmunology")),
        ),
        ("journals.id = articles.journal_id",),
    ),
    Table(
        "authors",
        "Author names (about 124,000), written 'Last, First'. One name can be several people.",
        (
            Column("id", "integer", "Primary key."),
            Column("full_name", "text", "'Last, First' (or 'Last, Initials'), or a group's name such as a consortium. "
                   "Unique as a name, not as a person.",
                   ("Melero, Ignacio", "Zitvogel, Laurence", "June, Carl H")),
        ),
        ("authors.id = article_authors.author_id",),
    ),
    Table(
        "article_authors",
        "Who wrote each article, in byline order, with each author's affiliation on that article.",
        (
            Column("article_id", "bigint", "The article, see articles.pmid."),
            Column("author_id", "integer", "The author, see authors.id."),
            Column("position", "integer", "Place in the byline: 1 is the first author, the highest number on an article is the last author."),
            Column("affiliation", "text", "Where the author worked, as free text such as 'Department of Oncology, ..., China'. "
                   "Several places are joined with '; '. NULL for about 10% of rows."),
        ),
        ("article_authors.article_id = articles.pmid", "article_authors.author_id = authors.id"),
    ),
    Table(
        "mesh_terms",
        "MeSH terms (about 6,800): PubMed's controlled vocabulary of topics, such as 'Neoplasms' or 'Cancer Vaccines'.",
        (
            Column("id", "integer", "Primary key."),
            Column("term", "text", "The MeSH name. Formal and sometimes surprising: PD-L1 is 'B7-H1 Antigen' (see the glossary).",
                   ("Neoplasms", "Immunotherapy", "Cancer Vaccines", "B7-H1 Antigen", "Receptors, Chimeric Antigen", "Humans")),
        ),
        ("mesh_terms.id = article_mesh.mesh_id",),
    ),
    Table(
        "article_mesh",
        "Which MeSH terms index each article, and which of them are its main topics.",
        (
            Column("article_id", "bigint", "The article, see articles.pmid."),
            Column("mesh_id", "integer", "The term, see mesh_terms.id."),
            Column("is_major", "boolean", "True when the term is a main topic of the article. False means it is only mentioned."),
        ),
        ("article_mesh.article_id = articles.pmid", "article_mesh.mesh_id = mesh_terms.id"),
    ),
)}

# Publication types that report a clinical trial in people. Not 'Clinical Trial Protocol'
# (a plan, without results) and not 'Clinical Trial, Veterinary'.
CLINICAL_TRIAL_TYPES = (
    "Clinical Trial", "Clinical Trial, Phase I", "Clinical Trial, Phase II", "Clinical Trial, Phase III",
    "Clinical Trial, Phase IV", "Randomized Controlled Trial", "Controlled Clinical Trial",
    "Pragmatic Clinical Trial", "Equivalence Trial", "Adaptive Clinical Trial",
)

# Drugs that are not MeSH terms here, so they are found in titles and abstracts instead.
DRUGS_NOT_IN_MESH = ("pembrolizumab", "atezolizumab", "durvalumab", "cemiplimab")

_TRIAL_LIST = ", ".join(f"'{t}'" for t in CLINICAL_TRIAL_TYPES)

RULES = (
    "Every article here matched the PubMed search \"cancer immunotherapy\" in its title or abstract, "
    "so all of them are cancer immunotherapy articles. 'How many articles' is COUNT(*) FROM articles.",

    "A question about a topic ('about X', 'on X', 'studying X') uses MeSH: join article_mesh and "
    "mesh_terms and require am.is_major, so X is a main topic. Without is_major an article only "
    "mentions X. Turn everyday words into MeSH names with the glossary and match them exactly "
    "(mt.term = 'Cancer Vaccines'). When unsure of a name, look it up first: "
    "SELECT term FROM mesh_terms WHERE term ILIKE '%word%'.",

    "About 5,900 articles, a fifth to a quarter of every year's, have no MeSH terms: PubMed doesn't "
    "index every journal or article with MeSH, and adds terms months after publication. Counts by "
    "MeSH topic leave these articles out. Say so when it matters, and for a fuller count also "
    "search the title and abstract.",

    "Reviews are kind = 'review', which includes systematic reviews, meta-analyses and scoping "
    "reviews. Editorials, comments, letters and news are kind = 'editorial'. Errata and retraction "
    "notices are kind = 'correction'. Everything else, original research and case reports included, "
    "is kind = 'research'.",

    "Finer types are in pub_types. A clinical trial in people has one of these types: "
    f"a.pub_types && ARRAY[{_TRIAL_LIST}]. Others: 'Case Reports', 'Meta-Analysis', "
    "'Systematic Review', 'Retracted Publication' (an article that was later retracted), "
    "'Preprint', and NIH funding as 'Research Support, N.I.H., Extramural' or "
    "'Research Support, N.I.H., Intramural'.",

    "Use articles.year for years. The newest issues are dated 2027 (published ahead of time). "
    "Use pub_date only for months.",

    "Joining article_authors or article_mesh repeats an article once per author or term, so count "
    "articles there with COUNT(DISTINCT a.pmid).",

    "Authors are written 'Last, First', such as 'Melero, Ignacio'. The same person can also appear "
    "with initials ('Zitvogel, Laurence' and 'Zitvogel, L'), and a common name such as 'Wang, Wei' "
    "belongs to many people, so counts by name are counts of names, not people. Match a name with "
    "full_name = 'Last, First', or ILIKE 'Last, F%' to include the variants.",

    "Author order: position = 1 is the first author. The last author has the highest position on "
    "the article: aa.position = (SELECT MAX(x.position) FROM article_authors x "
    "WHERE x.article_id = aa.article_id).",

    "Countries and institutions are free text in article_authors.affiliation: use ILIKE "
    "'%Germany%'. The United States is written both 'USA' and 'United States', so test both. These "
    "counts are approximate. Count articles, not author rows: COUNT(DISTINCT aa.article_id).",

    "Free full text means pmc_id IS NOT NULL. English means language = 'eng'.",

    "Keywords are mixed case, so compare with lower(): EXISTS (SELECT 1 FROM unnest(a.keywords) "
    "AS k WHERE lower(k) = 'pd-l1'). About 30% of articles have none, so prefer MeSH for topics.",

    "Drugs that are not MeSH terms here (" + ", ".join(DRUGS_NOT_IN_MESH) + ") are found with "
    "ILIKE on title and abstract.",

    "Lists return pmid, title and year (and the journal when it helps), newest first, with LIMIT 20 "
    "unless the question gives a number. Rankings need a tie-breaker: ORDER BY n DESC, name.",

    "Percentages are ROUND(100.0 * part / total, 1).",

    "Write one SELECT over the 6 PubMed tables only, with no comments.",
)

GLOSSARY = (
    Synonym("cancer or tumors in general", ("Neoplasms",)),
    Synonym("a specific cancer, such as lung, breast, colorectal or liver cancer",
            ("Lung Neoplasms", "Breast Neoplasms", "Colorectal Neoplasms", "Liver Neoplasms"),
            "MeSH names most cancers '<Organ> Neoplasms'. Look others up with ILIKE '%neoplasms%'."),
    Synonym("melanoma", ("Melanoma",), "Mouse melanoma models are 'Melanoma, Experimental'."),
    Synonym("non-small cell lung cancer, NSCLC", ("Carcinoma, Non-Small-Cell Lung",)),
    Synonym("hepatocellular carcinoma, HCC", ("Carcinoma, Hepatocellular",)),
    Synonym("glioblastoma, GBM", ("Glioblastoma",)),
    Synonym("PD-1", ("Programmed Cell Death 1 Receptor",)),
    Synonym("PD-L1", ("B7-H1 Antigen",)),
    Synonym("CTLA-4", ("CTLA-4 Antigen",)),
    Synonym("checkpoint inhibitors, checkpoint blockade", ("Immune Checkpoint Inhibitors",)),
    Synonym("CAR-T cells, CAR, chimeric antigen receptors", ("Receptors, Chimeric Antigen",),
            "For adoptive cell therapy in general (CAR-T, TIL therapy) use 'Immunotherapy, Adoptive'."),
    Synonym("cancer vaccines", ("Cancer Vaccines",)),
    Synonym("mRNA vaccines", ("mRNA Vaccines",)),
    Synonym("NK cells, natural killer cells", ("Killer Cells, Natural",)),
    Synonym("T cells, CD8 (killer) T cells, regulatory T cells (Tregs)",
            ("T-Lymphocytes", "CD8-Positive T-Lymphocytes", "T-Lymphocytes, Regulatory")),
    Synonym("tumor-infiltrating lymphocytes, TILs", ("Lymphocytes, Tumor-Infiltrating",)),
    Synonym("dendritic cells", ("Dendritic Cells",)),
    Synonym("macrophages", ("Macrophages",)),
    Synonym("tumor microenvironment, TME", ("Tumor Microenvironment",)),
    Synonym("gut microbiome, gut bacteria", ("Gastrointestinal Microbiome",)),
    Synonym("oncolytic viruses, oncolytic virotherapy", ("Oncolytic Virotherapy", "Oncolytic Viruses")),
    Synonym("nanoparticles, nanomedicine", ("Nanoparticles",)),
    Synonym("monoclonal antibodies", ("Antibodies, Monoclonal", "Antibodies, Monoclonal, Humanized")),
    Synonym("tumor biomarkers", ("Biomarkers, Tumor",)),
    Synonym("nivolumab, ipilimumab", ("Nivolumab", "Ipilimumab"),
            "These two drugs are MeSH terms; most others are not (see the rules)."),
    Synonym("COVID-19", ("COVID-19",)),
    Synonym("studies in people, in animals, in mice", ("Humans", "Animals", "Mice"),
            "Check tags: almost never main topics, so match them without is_major."),
)


def table_summaries() -> str:
    """One line per table, for choosing the tables a question needs."""
    return "\n".join(f"- {t.name}: {t.summary}" for t in TABLES.values())


def render_schema(tables: Iterable[str] | None = None) -> str:
    """The schema the SQL writer sees: columns with their meanings, real sample values and joins."""
    names = list(tables) if tables else list(TABLES)
    unknown = [n for n in names if n not in TABLES]
    if unknown:
        raise KeyError(f"not one of the 6 tables: {', '.join(unknown)}")
    blocks = []
    for name in names:
        table = TABLES[name]
        lines = [f"{table.name}: {table.summary}"]
        for col in table.columns:
            if col.internal:
                continue
            sample = f" Values such as {', '.join(repr(e) for e in col.examples)}." if col.examples else ""
            lines.append(f"  {col.name} {col.type}: {col.meaning}{sample}")
        lines += [f"  join: {j}" for j in table.joins]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_rules() -> str:
    """The PubMed rules and the glossary, for the SQL writer's instructions."""
    rules = "\n".join(f"{i}. {rule}" for i, rule in enumerate(RULES, 1))
    words = "\n".join(
        f"- {s.said}: {', '.join(repr(m) for m in s.mesh)}" + (f". {s.note}" if s.note else "")
        for s in GLOSSARY
    )
    return f"Rules\n{rules}\n\nEveryday words and their MeSH terms\n{words}"
