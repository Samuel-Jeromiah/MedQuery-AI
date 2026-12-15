"""
PubMed ETL: search -> fetch -> transform -> load into PostgreSQL, one chunk at a time.

Usage:
    python src/etl.py                     # every article on PUBMED_TOPIC (or PUBMED_MAX_ARTICLES)
    python src/etl.py --max 200           # a quick sample: the 200 most relevant
    python src/etl.py --since last        # only what PubMed added or changed since the last full run
    python src/etl.py --since 2026-11-01  # ... or since a given date

Settings come from .env: PUBMED_EMAIL and DATABASE_URL (required), PUBMED_TOPIC,
PUBMED_MAX_ARTICLES, PUBMED_REQUIRE_ABSTRACT, PUBMED_CHUNK_SIZE and PUBMED_API_KEY.

How a run works:
1. Search. One PubMed search returns at most 10,000 IDs, so a bigger result is split
   into date ranges until every range fits.
2. Work through the IDs in chunks (500 by default). For each chunk: fetch the records,
   retrying when PubMed has a hiccup, transform them, and save the chunk in its own
   transaction. A failed chunk is logged and skipped; chunks already saved stay saved.
3. Saving adds new articles and updates existing ones whose PubMed record changed
   (for example MeSH terms added later). Unchanged articles are left alone.
4. Every run is recorded in the etl_runs table.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from Bio import Entrez
from Bio.Entrez.Parser import CorruptedXMLError, NotXMLError
from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SCHEMA_FILE = ROOT / "sql" / "schema.sql"
SEARCH_CAP = 9_999                                # one search returns at most 10,000 IDs
EARLIEST = date(1800, 1, 1)
RETRY_WAITS = (2, 4, 8)                           # seconds to wait before each retry
LOCAL_ROLES = {"pubmed_user", "pubmed_readonly"}  # created by sql/setup_db.sql


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    return value.strip().strip('"').strip("'") if value is not None else None


def _pause() -> None:
    """Stay under NCBI's limit: 3 requests a second, or 10 with an API key."""
    time.sleep(0.11 if Entrez.api_key else 0.34)


# ---------------------------------------------------------------- retries --
TEMPORARY_ERRORS = (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                    TimeoutError, RuntimeError, CorruptedXMLError, NotXMLError)


def with_retries(call: Callable[[], Any], *, waits: Iterable[float] = RETRY_WAITS) -> Any:
    """Run `call`; on a temporary PubMed error, wait and try again (2 s, 4 s, 8 s)."""
    waits = list(waits)
    for attempt in range(len(waits) + 1):
        try:
            return call()
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or attempt == len(waits):
                raise                     # a real error, or out of retries
            error: Exception = e
        except TEMPORARY_ERRORS as e:
            if attempt == len(waits):
                raise
            error = e
        print(f"[RETRY] {type(error).__name__}: {error} - trying again in {waits[attempt]} s")
        time.sleep(waits[attempt])
    raise AssertionError("unreachable")


def _read(handle: Any) -> Any:
    try:
        return Entrez.read(handle)
    finally:
        handle.close()


# ----------------------------------------------------------------- search --
def build_query(topic: str, require_abstract: bool) -> str:
    query = f'"{topic}"[Title/Abstract]'
    return query + " AND hasabstract[FILT]" if require_abstract else query


def esearch(term: str, *, retmax: int, sort: str | None = None, datetype: str | None = None,
            mindate: date | None = None, maxdate: date | None = None) -> tuple[int, list[str]]:
    """One PubMed search: (number of matches, up to `retmax` PMIDs)."""
    params: dict[str, Any] = {"db": "pubmed", "term": term, "retmax": retmax}
    if sort:
        params["sort"] = sort
    if datetype:
        params.update(datetype=datetype, mindate=f"{mindate:%Y/%m/%d}", maxdate=f"{maxdate:%Y/%m/%d}")
    result = with_retries(lambda: _read(Entrez.esearch(**params)))
    _pause()
    return int(result["Count"]), list(result["IdList"])


def collect_pmids(term: str, start: date, end: date, *, datetype: str = "pdat",
                  search: Callable[..., tuple[int, list[str]]] = esearch) -> list[str]:
    """Every PMID matching `term` whose `datetype` date falls between start and end.

    A range with more matches than one search can return is split in half,
    again and again, until each piece fits.
    """
    count, _ = search(term, retmax=0, datetype=datetype, mindate=start, maxdate=end)
    if count == 0:
        return []
    if count > SEARCH_CAP and start < end:
        middle = start + (end - start) // 2
        return (collect_pmids(term, start, middle, datetype=datetype, search=search)
                + collect_pmids(term, middle + timedelta(days=1), end, datetype=datetype, search=search))
    if count > SEARCH_CAP:
        print(f"[WARN] {count:,} matches on {start}; keeping the first {SEARCH_CAP:,}")
    return search(term, retmax=SEARCH_CAP, datetype=datetype, mindate=start, maxdate=end)[1]


def find_pmids(query: str, *, max_articles: int | None, since: date | None,
               sort: str) -> tuple[int, list[str]]:
    """(matches in PubMed, PMIDs to load) for a full run, a sample or a since-run."""
    today = date.today()
    if since:                                  # only records added or changed since then
        pmids = collect_pmids(query, since, today, datetype="mdat")
        found = len(pmids)
    elif max_articles and max_articles <= SEARCH_CAP:
        found, pmids = esearch(query, retmax=max_articles, sort=sort)
    else:
        found, _ = esearch(query, retmax=0)
        pmids = collect_pmids(query, EARLIEST, date(today.year + 2, 12, 31))
    pmids = list(dict.fromkeys(pmids))         # drop duplicates, keep order
    if max_articles and len(pmids) > max_articles:
        pmids = sorted(pmids, key=int, reverse=True)[:max_articles]   # newest first
    if not since and not max_articles and len(pmids) < found:
        print(f"[WARN] collected {len(pmids):,} of {found:,} matching PMIDs")
    return found, pmids


# ------------------------------------------------------------------ fetch --
def fetch_chunk(pmids: list[str]) -> list[dict]:
    """Download the full PubMed records for one chunk of PMIDs."""
    def once() -> list[dict]:
        data = _read(Entrez.efetch(db="pubmed", id=",".join(pmids), rettype="xml", retmode="xml"))
        return list(data.get("PubmedArticle", []))

    records = with_retries(once)
    _pause()
    return records


# -------------------------------------------------------------- transform --
MONTHS = {name: number for number, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
EMAIL = re.compile(r"\s*(?:Electronic address:\s*)?[\w.+-]+@[\w-]+(?:\.[\w-]+)+\.?")

KIND_RULES = (   # the first match wins; anything else counts as research
    ("correction", {"Published Erratum", "Retraction of Publication", "Expression of Concern"}),
    ("editorial", {"Editorial", "Comment", "News", "Newspaper Article", "Letter", "Interview",
                   "Introductory Journal Article", "Biography", "Portrait"}),
    ("review", {"Review", "Systematic Review", "Meta-Analysis", "Scoping Review"}),
)


def classify_kind(pub_types: Iterable[str]) -> str:
    """research, review, editorial or correction, from PubMed's publication types."""
    types = set(pub_types)
    for kind, names in KIND_RULES:
        if types & names:
            return kind
    return "research"


def _parse_year(pubdate: dict) -> int | None:
    if pubdate.get("Year"):
        try:
            return int(str(pubdate["Year"]))
        except ValueError:
            pass
    medline = str(pubdate.get("MedlineDate", ""))
    m = re.search(r"\d{4}", medline)
    return int(m.group()) if m else None


def _month(value: Any) -> int | None:
    s = str(value or "").strip().lower()
    if s.isdigit():
        return int(s) if 1 <= int(s) <= 12 else None
    return MONTHS.get(s[:3])


def _pub_date(pubdate: dict) -> date | None:
    """The publication date; month and day are set to 1 when PubMed gives only part of it."""
    year = _parse_year(pubdate)
    if not year:
        return None
    if pubdate.get("Month"):
        month = _month(pubdate["Month"])
    else:                                      # e.g. MedlineDate "2016 Nov-Dec"
        found = re.search(r"\d{4}\s+([A-Za-z]{3})", str(pubdate.get("MedlineDate", "")))
        month = MONTHS.get(found.group(1).lower()) if found else None
    day = str(pubdate.get("Day", "")).strip()
    try:
        return date(year, month or 1, int(day) if (day.isdigit() and month) else 1)
    except ValueError:
        return date(year, 1, 1)


def _join_abstract(abstract_node: Any) -> str | None:
    parts = abstract_node.get("AbstractText", []) if abstract_node else []
    if not parts:
        return None
    cleaned: list[str] = []
    for p in parts:
        label = p.attributes.get("Label") if hasattr(p, "attributes") else None
        text_part = str(p).strip()
        if not text_part:
            continue
        cleaned.append(f"{label}: {text_part}" if label else text_part)
    return " ".join(cleaned) or None


def _author_name(au: dict) -> str | None:
    last = str(au.get("LastName", "")).strip()
    fore = str(au.get("ForeName", "")).strip()
    if last and fore:
        return f"{last}, {fore}"
    if last:
        return last
    coll = au.get("CollectiveName")
    return str(coll).strip() if coll else None


def _affiliation(author: dict) -> str | None:
    """Where an author works (every place listed), without email addresses."""
    places = []
    for info in author.get("AffiliationInfo", []):
        place = EMAIL.sub("", str(info.get("Affiliation", ""))).strip(" ;,.")
        if place:
            places.append(place)
    return "; ".join(places)[:1000] or None


def _mesh(citation: dict) -> list[dict]:
    """MeSH terms, each flagged when it is a main topic of the article."""
    terms: dict[str, bool] = {}
    for heading in citation.get("MeshHeadingList", []):
        descriptor = heading["DescriptorName"]
        major = descriptor.attributes.get("MajorTopicYN") == "Y" or any(
            q.attributes.get("MajorTopicYN") == "Y" for q in heading.get("QualifierName", []))
        name = str(descriptor).strip()
        terms[name] = terms.get(name, False) or major
    return [{"term": term, "major": major} for term, major in terms.items()]


def _article_ids(raw: dict) -> dict[str, str]:
    ids = raw.get("PubmedData", {}).get("ArticleIdList", [])
    return {str(i.attributes.get("IdType")): str(i).strip() for i in ids}


def _doi(article: dict, ids: dict[str, str]) -> str | None:
    if ids.get("doi"):
        return ids["doi"]
    for location in article.get("ELocationID", []):
        if location.attributes.get("EIdType") == "doi":
            return str(location).strip()
    return None


def record_hash(row: dict) -> str:
    """Fingerprint of everything saved for an article, to spot changes on the next run."""
    payload = {k: v for k, v in row.items() if k != "record_hash"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def transform(raw: dict) -> dict | None:
    """Turn one PubMed record into the row the loader saves, or None if it's unusable."""
    try:
        citation = raw["MedlineCitation"]
        article = citation["Article"]
        pmid = int(str(citation["PMID"]))
        title = str(article.get("ArticleTitle", "")).strip()
        if not title:
            return None
        pubdate = article["Journal"]["JournalIssue"]["PubDate"]
        ids = _article_ids(raw)
        pub_types = [str(t) for t in article.get("PublicationTypeList", [])]
        published = _pub_date(pubdate)
        languages = [str(lang) for lang in article.get("Language", [])]
        keywords = (str(k).strip() for group in citation.get("KeywordList", []) for k in group)
        row = {
            "pmid": pmid,
            "title": title,
            "abstract": _join_abstract(article.get("Abstract")),
            "year": _parse_year(pubdate),
            "pub_date": published.isoformat() if published else None,
            "journal": str(article["Journal"]["Title"]).strip() or None,
            "kind": classify_kind(pub_types),
            "pub_types": pub_types,
            "doi": _doi(article, ids),
            "pmc_id": ids.get("pmc"),
            "keywords": list(dict.fromkeys(k for k in keywords if k)),
            "language": languages[0] if languages else None,
            "authors": [{"name": name, "affiliation": _affiliation(au)}
                        for au in article.get("AuthorList", []) if (name := _author_name(au))],
            "mesh": _mesh(citation),
        }
        row["record_hash"] = record_hash(row)
        return row
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        print(f"[WARN] skipping malformed record: {e!r}")
        return None


# ------------------------------------------------------------------- load --
ARTICLE_COLUMNS = ("pmid", "title", "abstract", "year", "journal", "kind", "pub_types",
                   "pub_date", "doi", "pmc_id", "keywords", "language", "record_hash")

INSERT_JOURNALS = text("""
    INSERT INTO journals (name)
    SELECT DISTINCT n FROM unnest(CAST(:names AS text[])) AS n
    ON CONFLICT (name) DO NOTHING
""")

INSERT_AUTHORS = text("""
    INSERT INTO authors (full_name)
    SELECT DISTINCT n FROM unnest(CAST(:names AS text[])) AS n
    ON CONFLICT (full_name) DO NOTHING
""")

INSERT_MESH = text("""
    INSERT INTO mesh_terms (term)
    SELECT DISTINCT n FROM unnest(CAST(:names AS text[])) AS n
    ON CONFLICT (term) DO NOTHING
""")

# Adds new articles; rewrites an existing one only when its fingerprint changed.
# RETURNING lists the rows written; xmax = 0 marks the newly added ones.
UPSERT_ARTICLES = text("""
    INSERT INTO articles AS a (pmid, title, abstract, year, journal_id, kind, pub_types,
                               pub_date, doi, pmc_id, keywords, language, record_hash)
    SELECT r.pmid, r.title, r.abstract, r.year, j.id, r.kind, r.pub_types,
           r.pub_date, r.doi, r.pmc_id, r.keywords, r.language, r.record_hash
    FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(
        pmid bigint, title text, abstract text, year int, journal text, kind text,
        pub_types text[], pub_date date, doi text, pmc_id text, keywords text[],
        language text, record_hash text)
    LEFT JOIN journals j ON j.name = r.journal
    ON CONFLICT (pmid) DO UPDATE SET
        title = EXCLUDED.title, abstract = EXCLUDED.abstract, year = EXCLUDED.year,
        journal_id = EXCLUDED.journal_id, kind = EXCLUDED.kind, pub_types = EXCLUDED.pub_types,
        pub_date = EXCLUDED.pub_date, doi = EXCLUDED.doi, pmc_id = EXCLUDED.pmc_id,
        keywords = EXCLUDED.keywords, language = EXCLUDED.language,
        record_hash = EXCLUDED.record_hash, updated_at = now()
    WHERE a.record_hash IS DISTINCT FROM EXCLUDED.record_hash
    RETURNING pmid, (xmax = 0) AS inserted
""")

DELETE_AUTHOR_LINKS = text("DELETE FROM article_authors WHERE article_id = ANY(CAST(:pmids AS bigint[]))")
DELETE_MESH_LINKS = text("DELETE FROM article_mesh WHERE article_id = ANY(CAST(:pmids AS bigint[]))")

INSERT_AUTHOR_LINKS = text("""
    INSERT INTO article_authors (article_id, author_id, position, affiliation)
    SELECT r.article_id, au.id, r."position", r.affiliation
    FROM jsonb_to_recordset(CAST(:links AS jsonb)) AS r(
        article_id bigint, name text, "position" int, affiliation text)
    JOIN authors au ON au.full_name = r.name
    ON CONFLICT (article_id, author_id) DO NOTHING
""")

INSERT_MESH_LINKS = text("""
    INSERT INTO article_mesh (article_id, mesh_id, is_major)
    SELECT r.article_id, m.id, r.major
    FROM jsonb_to_recordset(CAST(:links AS jsonb)) AS r(article_id bigint, term text, major boolean)
    JOIN mesh_terms m ON m.term = r.term
    ON CONFLICT (article_id, mesh_id) DO NOTHING
""")


def load_chunk(engine: Engine, rows: list[dict]) -> dict[str, int]:
    """Save one chunk in a single transaction; return how many were added, updated, unchanged."""
    rows = list({r["pmid"]: r for r in rows}.values())
    if not rows:
        return {"inserted": 0, "updated": 0, "unchanged": 0}
    with engine.begin() as conn:
        conn.execute(INSERT_JOURNALS, {"names": sorted({r["journal"] for r in rows if r["journal"]})})
        articles = [{column: r[column] for column in ARTICLE_COLUMNS} for r in rows]
        written = conn.execute(UPSERT_ARTICLES, {"rows": json.dumps(articles)}).all()
        written_ids = {pmid for pmid, _ in written}
        if written_ids:
            # New or changed articles: replace their author and MeSH links
            todo = [r for r in rows if r["pmid"] in written_ids]
            conn.execute(INSERT_AUTHORS, {"names": sorted({a["name"] for r in todo for a in r["authors"]})})
            conn.execute(INSERT_MESH, {"names": sorted({m["term"] for r in todo for m in r["mesh"]})})
            conn.execute(DELETE_AUTHOR_LINKS, {"pmids": sorted(written_ids)})
            conn.execute(DELETE_MESH_LINKS, {"pmids": sorted(written_ids)})
            author_links = [{"article_id": r["pmid"], "name": a["name"], "position": i,
                             "affiliation": a["affiliation"]}
                            for r in todo for i, a in enumerate(r["authors"], start=1)]
            mesh_links = [{"article_id": r["pmid"], "term": m["term"], "major": m["major"]}
                          for r in todo for m in r["mesh"]]
            if author_links:
                conn.execute(INSERT_AUTHOR_LINKS, {"links": json.dumps(author_links)})
            if mesh_links:
                conn.execute(INSERT_MESH_LINKS, {"links": json.dumps(mesh_links)})
    inserted = sum(1 for _, is_new in written if is_new)
    return {"inserted": inserted, "updated": len(written) - inserted,
            "unchanged": len(rows) - len(written)}


# ------------------------------------------------------------ schema, log --
def ensure_schema(engine: Engine, schema_file: Path = SCHEMA_FILE) -> None:
    """Create or upgrade the tables. sql/schema.sql is safe to run again."""
    lines = schema_file.read_text(encoding="utf-8").splitlines()
    body = "\n".join(line for line in lines if not line.strip().startswith("--"))
    statements = [s.strip() for s in body.split(";") if s.strip()]
    skipped = 0
    with engine.begin() as conn:
        roles = set(conn.execute(text("SELECT rolname FROM pg_roles")).scalars())
        for statement in statements:
            if statement.upper().startswith("GRANT") and not LOCAL_ROLES <= roles:
                skipped += 1           # local-only roles from sql/setup_db.sql
                continue
            conn.execute(text(statement))
    note = f" (skipped {skipped} GRANT statements for local-only roles)" if skipped else ""
    print(f"[SCHEMA] tables up to date{note}")


def start_run(engine: Engine, topic: str, mode: str) -> int:
    with engine.begin() as conn:
        return conn.execute(text("INSERT INTO etl_runs (topic, mode) VALUES (:topic, :mode) RETURNING id"),
                            {"topic": topic, "mode": mode}).scalar_one()


def finish_run(engine: Engine, run_id: int, status: str, stats: dict[str, int],
               error: str | None) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE etl_runs SET finished_at = now(), status = :status, found = :found,
                   fetched = :fetched, inserted = :inserted, updated = :updated,
                   unchanged = :unchanged, skipped = :skipped, failed_chunks = :failed_chunks,
                   error = :error
            WHERE id = :id
        """), {**stats, "status": status, "error": error, "id": run_id})


def last_full_run_date(engine: Engine) -> date | None:
    """Start date of the last successful run that covered the whole topic."""
    with engine.connect() as conn:
        started = conn.execute(text("""
            SELECT max(started_at) FROM etl_runs
            WHERE status = 'ok' AND (mode = 'all' OR left(mode, 6) = 'since ')
        """)).scalar()
    return started.date() if started else None


def table_counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        return {t: conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one()
                for t in ("articles", "journals", "authors", "mesh_terms")}


# ------------------------------------------------------------------- main --
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load PubMed articles into PostgreSQL.")
    p.add_argument("--max", default=_env("PUBMED_MAX_ARTICLES", "all"),
                   help='how many articles: a number, or "all" (default: PUBMED_MAX_ARTICLES)')
    p.add_argument("--since", help='only articles PubMed added or changed since a date '
                                   '(YYYY-MM-DD), or "last" for the last full run')
    p.add_argument("--sort", default="relevance", choices=["relevance", "pub_date"],
                   help="which articles come first when --max is a number")
    p.add_argument("--chunk-size", type=int, default=int(_env("PUBMED_CHUNK_SIZE", "500") or 500))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    email, db_url = _env("PUBMED_EMAIL"), _env("DATABASE_URL")
    if not email or not db_url:
        print("[ERROR] set PUBMED_EMAIL and DATABASE_URL in .env")
        return 2
    Entrez.email, Entrez.tool = email, "MedQuery-AI"
    if _env("PUBMED_API_KEY"):
        Entrez.api_key = _env("PUBMED_API_KEY")
    topic = _env("PUBMED_TOPIC", "cancer immunotherapy") or "cancer immunotherapy"
    require_abstract = (_env("PUBMED_REQUIRE_ABSTRACT", "false") or "").lower() in {"1", "true", "yes"}
    max_articles = None if str(args.max).lower() in {"all", "0", ""} else int(args.max)

    engine = create_engine(db_url, pool_pre_ping=True)
    ensure_schema(engine)
    since = None
    if args.since:
        since = last_full_run_date(engine) if args.since == "last" else date.fromisoformat(args.since)
        if since is None:
            print("[ERROR] no earlier successful full run to continue from; run without --since first")
            return 2
    if since:
        mode = f"since {since}"
    elif max_articles:
        mode = f"top {max_articles} by {args.sort}"
    else:
        mode = "all"

    run_id = start_run(engine, topic, mode)
    stats = dict(found=0, fetched=0, inserted=0, updated=0, unchanged=0, skipped=0, failed_chunks=0)
    errors: list[str] = []
    status = "failed"
    started = time.time()
    try:
        query = build_query(topic, require_abstract)
        print(f"[CONFIG] run {run_id}: query={query!r} mode={mode} chunk={args.chunk_size}")
        stats["found"], pmids = find_pmids(query, max_articles=max_articles, since=since, sort=args.sort)
        print(f"[SEARCH] {stats['found']:,} matches in PubMed -> loading {len(pmids):,}")
        chunks = [pmids[i:i + args.chunk_size] for i in range(0, len(pmids), args.chunk_size)]
        for n, chunk in enumerate(chunks, start=1):
            try:
                records = fetch_chunk(chunk)
                rows = [row for row in (transform(r) for r in records) if row]
                result = load_chunk(engine, rows)
            except Exception as e:     # keep going; this chunk is retried on the next run
                stats["failed_chunks"] += 1
                errors.append(f"chunk {n}: {type(e).__name__}: {e}")
                print(f"[CHUNK {n}/{len(chunks)}] FAILED - {type(e).__name__}: {e}")
                continue
            stats["fetched"] += len(records)
            stats["skipped"] += len(records) - len(rows)
            for key in ("inserted", "updated", "unchanged"):
                stats[key] += result[key]
            print(f"[CHUNK {n}/{len(chunks)}] {len(records)} fetched: {result['inserted']} added, "
                  f"{result['updated']} updated, {result['unchanged']} unchanged")
        status = "partial" if stats["failed_chunks"] else "ok"
    except BaseException as e:
        errors.append(f"{type(e).__name__}: {e}")
        raise
    finally:
        try:
            finish_run(engine, run_id, status, stats, "\n".join(errors) or None)
        except Exception as e:
            print(f"[WARN] could not record the run in etl_runs: {e}")
    minutes = (time.time() - started) / 60
    print(f"[DONE] run {run_id} {status} in {minutes:.1f} min: {stats['inserted']:,} added, "
          f"{stats['updated']:,} updated, {stats['unchanged']:,} unchanged, "
          f"{stats['skipped']} skipped, {stats['failed_chunks']} failed chunks")
    print(f"[TOTALS] {table_counts(engine)}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
