"""Browse mode on the Explore page: search the articles, click one, and read it beside the table.

Search and filters run fixed, parameterized SQL (queries.py) on the main engine. Nothing a model
writes comes through here.
"""
from __future__ import annotations

import streamlit as st

from db import get_engine
from queries import KINDS, count_articles, get_article_detail, list_journals, search_articles, year_bounds
from ui.components import article_panel, pubmed_plain

MODE = "Browse articles"   # the Explore page's mode switch value for this mode
LIMIT = 200


@st.cache_data(ttl=600, show_spinner=False)
def _bounds() -> tuple[int, int]:
    return year_bounds(get_engine())


@st.cache_data(ttl=600, show_spinner=False)
def _journals() -> list[str]:
    return list_journals(get_engine())


@st.cache_data(ttl=300, show_spinner="Searching")
def _search(keyword: str, years: tuple[int, int], journals: tuple[str, ...], kind: str):
    """The newest LIMIT matches, and how many match in all."""
    engine, chosen = get_engine(), list(journals) or None
    df = search_articles(engine, keyword or None, years[0], years[1], chosen, LIMIT, kind=kind)
    df["title"] = df["title"].map(pubmed_plain)
    df["kind"] = df["kind"].str.capitalize()
    total = len(df) if len(df) < LIMIT else count_articles(engine, keyword or None, years[0], years[1], chosen,
                                                           kind=kind)
    return df, total


@st.cache_data(ttl=300, show_spinner=False)
def _detail(pmid: int) -> dict | None:
    return get_article_detail(get_engine(), pmid)


def _picked() -> None:
    """A row was clicked: show that article."""
    ss = st.session_state
    rows = ss[ss.browse_table].selection.rows
    if rows:
        ss.browse_pmid = ss.browse_pmids[rows[0]]


def _looked_up() -> None:
    """A PMID was typed: show that article."""
    ss = st.session_state
    typed = (ss.browse_lookup or "").strip()
    ss.browse_lookup_error = None
    if typed.isdigit():
        ss.browse_pmid = int(typed)
        ss.browse_table_version = ss.get("browse_table_version", 0) + 1   # clears the row highlight
    elif typed:
        ss.browse_lookup_error = "A PMID is a number, like 41463227."


def render() -> None:
    ss = st.session_state
    lo, hi = _bounds()
    # persist_state="session": the search and filters survive switching to Ask, or to another page, and back
    keyword = st.text_input("Search", key="browse_keyword", persist_state="session", icon=":material/search:",
                            label_visibility="collapsed",
                            placeholder="Search titles and abstracts: checkpoint, CAR-T, pembrolizumab").strip()
    f1, f2, f3 = st.columns([1.3, 2.2, 1], gap="medium")
    years = f1.slider("Years", lo, hi, (lo, hi), key="browse_years", persist_state="session")
    journals = f2.multiselect("Journals", _journals(), key="browse_journals", persist_state="session",
                              placeholder="All journals")
    kind = f3.selectbox("Kind", ("any", *KINDS), key="browse_kind", persist_state="session",
                        format_func=lambda k: "Any kind" if k == "any" else k.capitalize())
    df, total = _search(keyword, tuple(years), tuple(journals), kind)

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            shown = f" · showing the newest {len(df)}" if total > len(df) else ""
            st.markdown(f"**{total:,}** article{'s' if total != 1 else ''}{shown}", width="content")
            if not df.empty:
                st.download_button("CSV", df.to_csv(index=False), file_name="medquery_articles.csv",
                                   mime="text/csv", icon=":material/download:", type="tertiary", key="browse_csv")
        if df.empty:
            st.info("No articles match. Try fewer words, more years, or any kind.", icon=":material/search_off:")
        else:
            # a new search (or a PMID lookup) gets a new table, so a highlighted row never
            # points at a different article than the one shown
            search = (keyword, tuple(years), tuple(journals), kind, ss.get("browse_table_version", 0))
            ss.browse_table = f"browse_table_{abs(hash(search))}"
            ss.browse_pmids = df["pmid"].tolist()
            st.dataframe(df, key=ss.browse_table, on_select=_picked, selection_mode="single-row", hide_index=True,
                         height=560, column_order=("title", "year", "journal", "kind"),
                         column_config={"title": st.column_config.TextColumn("Title", width=300),
                                        "year": st.column_config.NumberColumn("Year", format="%d", width=56),
                                        "journal": st.column_config.TextColumn("Journal", width=140),
                                        "kind": st.column_config.TextColumn("Kind", width=84)})
            st.caption("Click a row to read the article.")
    with right:
        st.text_input("Look up a PMID", key="browse_lookup", on_change=_looked_up, persist_state="session",
                      placeholder="e.g. 41463227", icon=":material/tag:")
        if ss.get("browse_lookup_error"):
            st.caption(ss.browse_lookup_error)
        pmid = ss.get("browse_pmid")
        if pmid is None:
            st.info("Click a row in the table, or look up a PMID, to read an article here.",
                    icon=":material/arrow_back:")
        else:
            article = _detail(pmid)
            if article is None:
                st.warning(f"No article with PMID {pmid} is in this database.")
            else:
                article_panel(article)
