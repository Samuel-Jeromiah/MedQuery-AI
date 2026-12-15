"""Small UI pieces the pages share: the page column, the page header and the link to the next page."""
from __future__ import annotations

import base64
import re
from pathlib import Path

import streamlit as st

from ui import session

_MARKDOWN_CHARS = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$])")

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ICON = str(ASSETS / "icon.svg")
LOGO = str(ASSETS / "logo.svg")
PAGE_WIDTH = 1600   # the widest a page's content gets: most of a 1920 px screen, still readable

# The pages after sign-in, in order: (file, title, one line about it).
PAGES = (
    ("views/overview.py", "Overview", "The problem, the approach, and the full architecture of the Claude agent."),
    ("views/explore.py", "Explore", "Ask questions in plain English and see the SQL behind each answer, or browse "
                                    "and read the articles."),
    ("views/results.py", "Results", "How the Claude agent scored on 20 gold questions, how fast it was, "
                                    "and what it cost."),
)


def plain(text: str | None) -> str:
    """Text to show exactly as written: markdown characters are escaped, so a title with
    * or $ in it (or a question someone typed) can't turn into formatting or math."""
    return _MARKDOWN_CHARS.sub(r"\\\1", text or "")


def _unwrap_scripts(text: str) -> str:
    """PubMed's <sup>/<sub> as plain text: CD8<sup>+</sup> -> CD8+, 10<sup>6</sup> -> 10^6, CO<sub>2</sub> -> CO2."""
    text = re.sub(r"<sup>\s*([+\-−])\s*</sup>", r"\1", text, flags=re.I)
    text = re.sub(r"<sup>(.*?)</sup>", r"^\1", text, flags=re.I)
    return re.sub(r"</?(sub|u)>", "", text, flags=re.I)


def pubmed_plain(text: str | None) -> str:
    """A PubMed title or abstract with its inline tags (<i>, <b>, <sup>, ...) taken out, for tables."""
    return re.sub(r"</?(i|b|em|strong)>", "", _unwrap_scripts(text or ""), flags=re.I)


def pubmed_markdown(text: str | None) -> str:
    """A PubMed title or abstract for st.markdown: everything escaped, except that its <i> and <b>
    tags become italics and bold."""
    escaped = plain(_unwrap_scripts(text or ""))
    escaped = re.sub(r"\\</?(?:i|em)\\>", "*", escaped, flags=re.I)
    return re.sub(r"\\</?(?:b|strong)\\>", "**", escaped, flags=re.I)


def authors_line(authors: list[str], shown: int = 12) -> str:
    """The first authors, then how many more."""
    if not authors:
        return "No authors on file."
    rest = len(authors) - shown
    return "; ".join(authors[:shown]) + (f"; and {rest} more" if rest > 0 else "")


def article_panel(a: dict) -> None:
    """One article: title, year, journal and kind, links, topics, keywords, authors, abstract."""
    with st.container(border=True):
        st.markdown(f"**{pubmed_markdown(a['title'] or 'Untitled')}**")
        meta = " · ".join(plain(str(x)) for x in (a.get("year"), a.get("journal")) if x)
        st.markdown(meta + (f" :primary-badge[{a['kind'].capitalize()}]" if a.get("kind") else ""))
        with st.container(horizontal=True, wrap=True, gap="small"):
            st.link_button("PubMed", f"https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/", icon=":material/open_in_new:")
            if a.get("doi"):
                st.link_button("DOI", f"https://doi.org/{a['doi']}", icon=":material/link:")
            if a.get("pmc_id"):
                st.link_button("Free full text", f"https://pmc.ncbi.nlm.nih.gov/articles/{a['pmc_id']}/",
                               icon=":material/menu_book:")
        main = a.get("main_topics") or []
        if main:
            st.markdown("**Main topics**")
            st.markdown(" ".join(f":primary-badge[{plain(t)}]" for t in main))
        other = [t for t in a.get("mesh_terms") or [] if t not in set(main)]
        if other:
            st.markdown("**Other MeSH terms**")
            st.caption(plain(", ".join(other)))
        if a.get("keywords"):
            st.markdown("**Keywords**")
            st.caption(plain(", ".join(a["keywords"])))
        st.markdown(f"**Authors** · {len(a['authors'])}")
        st.caption(plain(authors_line(a["authors"])))
        st.markdown("**Abstract**")
        with st.container(height=300, border=False):
            st.markdown(pubmed_markdown(a["abstract"]) if a.get("abstract") else "_No abstract on file._")
        st.caption(f"PMID {a['pmid']}" + (f" · {plain(', '.join(a['pub_types']))}" if a.get("pub_types") else ""))


PALETTE_FIXES = """<style>
/* SQL highlighting in the palette: Streamlit's code colors are fixed (keywords blue), not themed */
[data-testid="stCode"] .token.keyword, [data-testid="stCode"] .token.function,
[data-testid="stCode"] .token.builtin { color: #7A2E5B; }
[data-testid="stCode"] .token.string { color: #4A6B27; }
[data-testid="stCode"] .token.number, [data-testid="stCode"] .token.boolean { color: #8A6508; }
[data-testid="stCode"] .token.operator, [data-testid="stCode"] .token.punctuation { color: #6E5367; }
/* two links that would otherwise keep the browser's default blue */
[data-testid="stSkipToContent"], a[data-testid="stPageLink-NavLink"] { color: #7A2E5B; }
</style>"""


def palette_fixes() -> None:
    """The few colors the theme can't reach (every page gets this through app.py)."""
    st.html(PALETTE_FIXES)


def icon(size: int = 56) -> None:
    """The MedQuery icon as a plain <img> (st.image would add a fullscreen button)."""
    svg = Path(ICON).read_text(encoding="utf-8").replace('width="32" height="32"', f'width="{size}" height="{size}"', 1)
    data = base64.b64encode(svg.encode()).decode()
    st.markdown(f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" alt="MedQuery">',
                unsafe_allow_html=True)


def page(width: int = PAGE_WIDTH):
    """A centered column for a page's content: it fills the screen up to PAGE_WIDTH."""
    return st.container(horizontal_alignment="center").container(width=width)


def header(step: int, title: str, lead: str) -> None:
    """The page's top: its place in the order with the account chip beside it, then the title
    and one line, at full width so they never wrap around the chip on a phone."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.markdown(f":primary[**{step} of {len(PAGES)}**]", width="content")
        session.account_chip()
    st.title(title, anchor=False)
    st.markdown(lead)


def next_link(step: int, label: str | None = None) -> None:
    """A button to the page after this one, if there is one."""
    if step < len(PAGES):
        path, title, _ = PAGES[step]
        if st.button(label or f"Next: {title}", type="primary", icon=":material/arrow_forward:",
                     icon_position="right", key=f"next_{step}"):
            st.switch_page(path)


def tiles(items) -> None:
    """A row of figures, one bordered tile each: (label, value, note)."""
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        with col.container(border=True, height="stretch"):
            st.metric(label, value)
            st.caption(note)


def cards(items, columns: int | None = None, numbered: bool = False) -> None:
    """A row of bordered cards, one per (icon, title, text). On a phone the row stacks."""
    cols = st.columns(columns or len(items), gap="medium")
    for i, (col, (icon, title, text)) in enumerate(zip(cols, items), start=1):
        with col.container(border=True, height="stretch"):
            mark = f":primary-badge[{i}]" if numbered else icon
            st.markdown(f"{mark} **{title}**")
            st.markdown(text)
