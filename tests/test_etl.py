"""Offline tests for src/etl.py: no network and no database needed."""
from datetime import date, timedelta
from pathlib import Path
import urllib.error

import pytest
from Bio import Entrez

import etl

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def records():
    with open(FIXTURES / "sample_records.xml", "rb") as fh:
        parsed = Entrez.read(fh)
    return {str(r["MedlineCitation"]["PMID"]): r for r in parsed["PubmedArticle"]}


# ------------------------------------------------------------- transform --
def test_research_article_fields(records):
    row = etl.transform(records["11111111"])
    assert row["pmid"] == 11111111
    assert row["title"] == "A synthetic study of tumour immunity."
    assert row["abstract"] == "BACKGROUND: Tumours evade immune attack. RESULTS: Systemic responses were required."
    assert row["journal"] == "Journal of Example Immunology"
    assert row["year"] == 2017
    assert row["pub_date"] == "2017-01-26"
    assert row["kind"] == "research"
    assert row["pub_types"] == ["Journal Article", "Research Support, N.I.H., Extramural"]
    assert row["doi"] == "10.1000/example.123"
    assert row["pmc_id"] == "PMC1234567"
    assert row["keywords"] == ["mass cytometry", "tumor immunology"]   # duplicate dropped
    assert row["language"] == "eng"


def test_authors_keep_order_and_drop_email_addresses(records):
    authors = etl.transform(records["11111111"])["authors"]
    assert [a["name"] for a in authors] == ["Doe, Jane A", "Roe, Richard", "Example Study Group"]
    assert authors[0]["affiliation"] == "Department of Pathology, Example University, Boston, MA, USA"
    assert authors[1]["affiliation"] == "Institute A, City, Country; Institute B, City, Country"
    assert authors[2]["affiliation"] is None


def test_mesh_terms_flag_main_topics(records):
    assert etl.transform(records["11111111"])["mesh"] == [
        {"term": "Animals", "major": False},
        {"term": "Immunotherapy", "major": True},
        {"term": "Neoplasms", "major": True},      # main topic through its qualifier
    ]


def test_correction_notice_with_partial_date(records):
    row = etl.transform(records["22222222"])
    assert row["kind"] == "correction"
    assert row["year"] == 2016
    assert row["pub_date"] == "2016-11-01"         # "2016 Nov-Dec": day set to 1
    assert row["doi"] == "10.1000/example.124"     # taken from ELocationID
    assert row["pmc_id"] is None
    assert row["abstract"] is None
    assert row["authors"] == [] and row["mesh"] == [] and row["keywords"] == []


def test_unusable_records_are_skipped():
    assert etl.transform({"MedlineCitation": {"PMID": "5", "Article": {"ArticleTitle": "  "}}}) is None
    assert etl.transform({}) is None


@pytest.mark.parametrize("types, kind", [
    (["Journal Article"], "research"),
    (["Journal Article", "Randomized Controlled Trial"], "research"),
    (["Review"], "review"),
    (["Journal Article", "Systematic Review"], "review"),
    (["Editorial"], "editorial"),
    (["Comment", "Journal Article"], "editorial"),
    (["Published Erratum"], "correction"),
    ([], "research"),
])
def test_classify_kind(types, kind):
    assert etl.classify_kind(types) == kind


def test_fingerprint_changes_when_mesh_terms_change(records):
    row = etl.transform(records["11111111"])
    assert etl.record_hash(dict(row)) == row["record_hash"]
    with_new_term = dict(row, mesh=row["mesh"] + [{"term": "Melanoma", "major": False}])
    assert etl.record_hash(with_new_term) != row["record_hash"]


# ---------------------------------------------------------------- search --
def test_collect_pmids_splits_ranges_past_the_search_cap(monkeypatch):
    monkeypatch.setattr(etl, "SEARCH_CAP", 10)
    start = date(2020, 1, 1)
    by_day = {start + timedelta(days=i): str(1000 + i) for i in range(35)}   # 35 records
    id_searches = []

    def fake_search(term, *, retmax, datetype=None, mindate=None, maxdate=None, sort=None):
        ids = [pmid for day, pmid in by_day.items() if mindate <= day <= maxdate]
        if retmax:
            id_searches.append(len(ids))
        return len(ids), ids[:retmax]

    ids = etl.collect_pmids("q", start, start + timedelta(days=60), search=fake_search)
    assert sorted(ids) == sorted(by_day.values())
    assert all(n <= 10 for n in id_searches)       # every ID search fit under the cap


# --------------------------------------------------------------- retries --
def test_retries_recover_from_temporary_errors():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("temporary")
        return "ok"

    assert etl.with_retries(flaky, waits=(0, 0, 0)) == "ok"
    assert len(calls) == 3


def test_retries_give_up_and_skip_real_errors():
    def always_down():
        raise urllib.error.URLError("down")

    with pytest.raises(urllib.error.URLError):
        etl.with_retries(always_down, waits=(0, 0))

    calls = []

    def bad_request():
        calls.append(1)
        raise urllib.error.HTTPError("https://example.org", 400, "Bad Request", None, None)

    with pytest.raises(urllib.error.HTTPError):
        etl.with_retries(bad_request, waits=(0, 0))
    assert len(calls) == 1                          # a 400 isn't worth retrying
