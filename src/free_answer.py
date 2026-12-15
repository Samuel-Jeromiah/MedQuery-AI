"""Free answers for the live app: questions answered with no Claude call, ever.

1. Small talk ("hi", "thanks", "what can you do") gets a fixed reply.
2. Rules read the question: its shape (a count, a yearly trend, a ranking, a breakdown, a list or
   one article), its subject (a MeSH topic, words to look for, an author, a place or a PMID) and
   its filters (years, kind, how many).
3. The one tested template with that shape and subject answers, its blanks filled from the
   question. A template is never used when it would leave part of the question out: a kind or
   years it can't filter on, a second topic, a journal, two answers in one, or words the rules
   didn't understand. That answer would look right and be wrong, so it is refused instead.
4. If no template fits, a solved question answers when it is nearly the same question with the
   same numbers. Its SQL runs as written.
5. Otherwise there is no answer, and the closest questions it can answer are offered.

The search by meaning (the fastembed model, on the server) finds the solved questions and the
suggestions. Every query runs through safe_sql.safe_execute: checked, read-only, 5-second limit.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from agent import memory
from agent.catalog import GLOSSARY
from agent.templates import BY_ID, YEAR_MAX, YEAR_MIN, Template

EXAMPLE_MIN = 0.92        # a solved question answers only when it is nearly the same question
SUGGESTIONS = 3

# ------------------------------------------------------------------------ small talk --
_CHAT_WORDS = frozenset("""
hi hello hey hiya yo sup howdy there how are you doing today good morning afternoon evening night thanks thank
ok okay cool great nice awesome bye goodbye later what whats can do who is this help me please fine well and u r
ur your name it going see again""".split())


def is_small_talk(question: str) -> bool:
    words = re.findall(r"[a-z]+", question.lower().replace("'", ""))
    return 0 < len(words) <= 12 and all(w in _CHAT_WORDS for w in words)


# ----------------------------------------------------------------------------- shape --
SHAPES = (   # in order of precedence
    ("details", r"\bpmid\b|\bpubmed\s+id\b|\barticle\s+(?:no\.?\s*|#)?\d{6,9}\b"),
    ("per_year", r"\b(?:each|per|every|by|a)\s+year\b|\byearly\b|\bannual(?:ly)?\b|\bover\s+(?:the\s+)?(?:years|time)\b"
                 r"|\btrends?\b|\bgr[eo]wn?\b|\bgrowth\b|\bchanged?\b"),
    ("breakdown", r"\b(?:each|every|by|per)\s+(?:kind|type|phase)s?\b|\bbreak(?:ing)?\s+(?:\w+\s+){0,4}down\b"
                  r"|\bbreakdown\b|\bversus\b|\bvs\b|\b(?:article|trial)\s+types\b|\btypes\s+of\b|\bkinds\s+of\b"
                  r"|\bphase\s+(?:i|ii|iii|iv|1|2|3|4)\b.*\btrials?\b"),
    ("ranking", r"\btop\b|\bmost\b(?!\s+recent)|\bleading\b|\bprolific\b|\bfrequent\b|\bbiggest\b|\blargest\b"),
    ("count", r"\bhow\s+many\b|\bnumber\s+of\b|\bcounts?\b|\bhow\s+often\b"),
    ("list", r"\blist\b|\bshow\b|\bfind\b|\bsearch\b|\bwhich\s+(?:articles|papers|studies|reviews)\b|\bnewest\b"
             r"|\blatest\b|\brecent\b|\bwhat\s+(?:has|have|did)\b|\bpublications\s+of\b|\b(?:papers|articles)\s+by\b"),
)
_CLASHES = ({"per_year", "ranking"}, {"per_year", "breakdown"}, {"ranking", "breakdown"})


def shapes_of(question: str) -> list[str]:
    q = question.lower()
    return [name for name, pattern in SHAPES if re.search(pattern, q)]


# --------------------------------------------------------------------------- filters --
_Y = r"(1[89]\d\d|20\d\d)"


def years(question: str) -> tuple[int | None, int | None] | None:
    """(from, to), either one None when open. None when the years are ambiguous (two years with
    no range between them): better no answer than a guessed range."""
    q = question.lower()
    m = (re.search(rf"\bbetween\s+{_Y}\s+and\s+{_Y}\b", q)
         or re.search(rf"\bfrom\s+{_Y}\s*(?:to|through|thru|until|till|-|–)\s*{_Y}\b", q)
         or re.search(rf"\b{_Y}\s*(?:-|–|to|through)\s*{_Y}\b", q))
    if m:
        first, last = sorted(map(int, m.groups()))
        return first, last
    if m := re.search(rf"\b(since|from|after|starting(?:\s+in)?)\s+{_Y}\b", q):
        return int(m[2]) + (m[1] == "after"), None
    if m := re.search(rf"\b(before|until|till|through|up\s+to)\s+{_Y}\b", q):
        return None, int(m[2]) - (m[1] == "before")
    found = sorted(set(map(int, re.findall(rf"\b{_Y}\b", q))))
    if len(found) == 1:
        return found[0], found[0]
    return (None, None) if not found else None


def kinds(question: str) -> set[str]:
    q = question.lower()
    found = set()
    if re.search(r"\breviews?\b", q):
        found.add("review")
    if (re.search(r"\b(?:original|primary)\s+research\b|\bresearch\s+(?:articles?|papers?|studies)\b", q)
            or (found and re.search(r"\bresearch\b", q))):          # "research and how many are reviews"
        found.add("research")
    if re.search(r"\beditorials?\b", q):
        found.add("editorial")
    if re.search(r"\bcorrections?\b|\berrat(?:um|a)\b", q):
        found.add("correction")
    return found


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "fifty": 50}


def limit(question: str) -> int | None:
    q = question.lower()
    for word, n in _NUMBER_WORDS.items():
        q = re.sub(rf"\b{word}\b", str(n), q)
    for pattern in (r"\btop\s+(\d{1,3})\b", r"\b(?:latest|newest|first|last|most\s+recent)\s+(\d{1,3})\b",
                    r"\b(\d{1,3})\s+(?:most|newest|latest|recent|top|biggest|largest|leading)\b",
                    r"\b(\d{1,3})\s+(?:journals|authors|topics|articles|papers|reviews|studies|names|subjects|themes)\b"):
        if (m := re.search(pattern, q)) and 1 <= int(m[1]) <= 100:
            return int(m[1])
    return None


# -------------------------------------------------------------------------- subjects --
_END = (r"(?=\s+(?:each|per|every|in|since|from|between|after|before|during|by|over|as|for|published|appeared"
        r"|came|come|and\s+how)\b|\s*[?.!,;]|\s*$)")
_QO, _QC = r"['\"“‘]?", r"['\"”’]?"
_WORDS = (
    rf"\bmention(?:s|ed|ing)?\s+(?:the\s+(?:words?|phrase|term)\s+)?{_QO}(?P<w>.+?){_QC}{_END}",
    rf"\btalk(?:s|ed|ing)?\s+about\s+{_QO}(?P<w>.+?){_QC}{_END}",
    rf"\b(?:with|containing|contain)\s+{_QO}(?P<w>.+?){_QC}\s+in\s+(?:the\s+|their\s+)?(?:titles?|abstracts?|text)\b",
    rf"\bhow\s+often\s+(?:has|have|does|do|is|are|did)\s+{_QO}(?P<w>.+?){_QC}\s+"
    r"(?:come\s+up|appeared?|been\s+mentioned|mentioned|show(?:n)?\s+up)\b",
)


def words(question: str) -> tuple[str, str] | None:
    """(the words to look for, the text that asked for them)."""
    if re.search(r"\baffiliations?\s+(?:mentions?|includes?|contains?|names?)\b", question, re.IGNORECASE):
        return None
    for pattern in _WORDS:
        if m := re.search(pattern, question, re.IGNORECASE):
            found = m["w"].strip(" '\"“”‘’")
            if 1 <= len(found) <= 60:
                return found, m[0]
    return None


_TOKENS = r"(?P<n>[A-Za-z][\w'\-.]*(?:,?\s+[A-Za-z][\w'\-.]*){0,3})"
_AUTHOR = (rf"\b(?:written\s+by|authored\s+by|by)\s+{_TOKENS}",
           rf"\bwhat\s+(?:has|have|did)\s+{_TOKENS}\s+(?:published|written|publish|write)\b",
           rf"\b(?:publications|papers|articles|work)\s+of\s+{_TOKENS}")
_STOP = {"since", "in", "from", "newest", "latest", "first", "published", "during", "between", "after", "before",
         "and", "or", "each", "per", "on", "about", "as", "sorted", "ordered", "please", "with", "for", "by", "to",
         "have", "has", "had", "are", "is", "was", "were", "who", "that", "which", "came", "come", "appeared"}
_NOT_A_NAME = {"number", "year", "years", "kind", "kinds", "type", "types", "phase", "phases", "journal", "journals",
               "month", "months", "language", "country", "topic", "topics", "author", "authors", "the", "a", "an",
               "date", "count", "frequency", "title", "name", "affiliation", "subject", "subjects", "level", "this"}


def _cut(raw: str) -> list[str]:
    tokens: list[str] = []
    for token in raw.replace(",", " , ").split():
        if token.lower().strip(".") in _STOP:
            break
        tokens.append(token)
    return tokens


def author(question: str) -> tuple[str, str] | None:
    """('Last, First' or 'Last', the text that named them)."""
    for pattern in _AUTHOR:
        if not (m := re.search(pattern, question, re.IGNORECASE)):
            continue
        tokens = _cut(m["n"])
        if not tokens or tokens[0].lower() in _NOT_A_NAME:
            continue
        said = " ".join(tokens).replace(" , ", ", ").strip(" ,")
        if "," in said:
            name = said
        else:
            parts = [p for p in said.split() if not re.fullmatch(r"[A-Za-z]\.?", p)]   # drop middle initials
            name = parts[0] if len(parts) == 1 else f"{parts[-1]}, {parts[0]}"
        if said.islower():
            name = name.title()
        return name, said
    return None


_PLACE_CUE = (r"\b(?:authors?|researchers?|groups?|institutions?|affiliations?|affiliated|universit(?:y|ies)"
              r"|hospitals?|centers?|centres?|comes?\s+from|involv(?:e|es|ing))\b")
_PLACE = (r"\baffiliations?\s+(?:mentions?|includes?|contains?|names?)\s+(?:the\s+)?(?P<p>[A-Za-z][\w.&'\-]*(?:\s+[A-Za-z][\w.&'\-]*){0,3})",
          r"\b(?:from|in|at)\s+(?:the\s+)?(?P<p>[A-Za-z][\w.&'\-]*(?:\s+[A-Za-z][\w.&'\-]*){0,3})",
          r"\binvolv(?:e|es|ing)\s+(?:the\s+)?(?P<p>[A-Za-z][\w.&'\-]*(?:\s+[A-Za-z][\w.&'\-]*){0,3})")
_NOT_A_PLACE = {"the", "this", "each", "every", "our", "my", "a", "an", "total", "all", "their", "them", "it", "least",
                "reviews", "articles", "papers", "abstracts", "titles", "journals", "database", "field", "area"}
_PLACE_NAMES = {"us": "USA", "u.s.": "USA", "u.s": "USA", "united states": "USA", "america": "USA",
                "united states of america": "USA"}


def place(question: str) -> tuple[str, str] | None:
    """(the place as written in addresses, the text that named it), when the question is about
    where authors work."""
    if not re.search(_PLACE_CUE, question, re.IGNORECASE):
        return None
    for pattern in _PLACE:
        for m in re.finditer(pattern, question, re.IGNORECASE):
            tokens = _cut(m["p"])
            if not tokens or tokens[0].lower() in _NOT_A_PLACE or tokens[0][0].isdigit():
                continue
            said = " ".join(tokens).strip(" .?")
            name = _PLACE_NAMES.get(said.lower(), said.title() if said.islower() else said)
            return name, said
    return None


def pmid(question: str) -> tuple[int, str] | None:
    m = re.search(r"\b(?:pmid|pubmed\s+id)\s*[:#]?\s*(\d{5,9})\b|\barticle\s+(?:no\.?\s*|#)?(\d{6,9})\b", question,
                  re.IGNORECASE)
    return (int(m[1] or m[2]), m[0]) if m else None


# ------------------------------------------------------------------ topics and journals --
# MeSH terms that are words any question here may use, not a topic someone is asking about
GENERIC = frozenset("""humans human animals animal female male mice mouse neoplasms neoplasm immunotherapy research
time publications publication cell cells review reviews journal journals author authors articles article topic
topics language english databases database data methods therapeutics patients patient cancer cancers tumor tumors
tumour tumours phase trials trial clinical trials year years names name subjects subject themes theme growth count
counting abstracts titles title text texts work focus field area""".split())


def _norm(text: str) -> str:
    text = re.sub(r"['’]s\b", "", text.lower())            # possessives: "journal's" is "journal"
    return " ".join(re.sub(r"[^a-z0-9\-']+", " ", text).split())


@dataclass(frozen=True)
class Knowledge:
    """What the rules recognise, built once from the database: every way of naming a MeSH topic
    (longest first) and the journal names."""
    topics: tuple[tuple[str, str], ...]
    journals: frozenset[str]


def knowledge(mesh_terms: list[str], journal_names: list[str]) -> Knowledge:
    """Topics come from the MeSH terms themselves, their natural word order (Killer Cells, Natural ->
    natural killer cells), "<organ> cancer" for "<Organ> Neoplasms", and the glossary's everyday names
    (PD-L1, CAR-T, ...). Journals of two or more words are kept: one-word names ("Cancers") are words."""
    aliases: dict[str, str] = {}

    def add(said: str, term: str) -> None:
        said = _norm(said)
        if len(said) < 2 or said in GENERIC:
            return
        aliases.setdefault(said, term)
        variant = said[:-1] if said.endswith("s") and len(said) > 3 else said + "s"
        if variant not in GENERIC:
            aliases.setdefault(variant, term)

    for term in mesh_terms:
        add(term, term)
        head, _, rest = term.partition(", ")
        if rest and "," not in rest:
            add(f"{rest} {head}", term)
        if term.endswith(" Neoplasms"):
            organ = term[: -len(" Neoplasms")]
            for noun in ("cancer", "tumor", "tumour"):
                add(f"{organ} {noun}", term)
    for s in GLOSSARY:
        if any(x in s.said for x in ("such as", "in general", "studies in")):
            continue
        phrases = [p.strip() for p in s.said.split(", ")]
        for i, phrase in enumerate(phrases):
            term = s.mesh[i] if len(phrases) == len(s.mesh) else s.mesh[0]
            add(re.sub(r"\s*\([^)]*\)", "", phrase), term)
            for inner in re.findall(r"\(([^)]*)\)", phrase):
                if inner.isalpha() and inner.lower() != "killer":
                    add(inner, term)
    journals = frozenset(n for n in (_norm(j) for j in journal_names) if " " in n)
    return Knowledge(tuple(sorted(aliases.items(), key=lambda kv: -len(kv[0]))), journals)


def topics(question: str, known: Knowledge) -> list[tuple[str, str]]:
    """The MeSH topics named in the question, as (MeSH term, the words that named it). Where
    names overlap, the longest wins: 'non-small cell lung cancer', not 'lung cancer'."""
    text = f" {_norm(question)} "
    taken: list[tuple[int, int]] = []
    found: list[tuple[str, str]] = []
    for said, term in known.topics:
        start = text.find(f" {said} ")
        while start != -1:
            span = (start, start + len(said) + 2)
            if not any(s < span[1] and span[0] < e for s, e in taken):
                taken.append(span)
                if term not in [t for t, _ in found]:
                    found.append((term, said))
            start = text.find(f" {said} ", start + 1)
    return found


def _as_written(question: str, said: str) -> str:
    """The words that named a topic, as the question wrote them ("CAR-T cells", not "car-t cells")."""
    pattern = r"[\s,]+".join(re.escape(w) for w in said.split())
    m = re.search(rf"(?<![\w-]){pattern}(?![\w-])", question, re.IGNORECASE)
    return m[0] if m else said


def journal_named(question: str, known: Knowledge) -> str | None:
    text = f" {_norm(question)} "
    return next((j for j in known.journals if f" {j} " in text), None)


# ------------------------------------------------------------------- understood words --
# The words a question can have around its subject and filters. Any other word is something the
# rules didn't understand, so no template answers: it could be a filter the answer would leave out
# ("How many articles are written in Japanese?" must not get the count of all articles).
_UNDERSTOOD = frozenset("""
a an the of in on at to for from by with about and or is are was were be been being do does did have has had
there this that these those it its me my our we you your i what which who whom where when how many much number
count counts show list find give tell get search please all any each every per year years yearly annual annually
over time since after before between until till through thru up most more top common commonly frequent frequently
leading prolific biggest largest newest latest recent recently first last articles article papers paper
publications publication studies study works work items records database data set published publish publishes
publishing came come comes out appear appeared appears total overall so far ever been grown grow growth changed
change trend trends versus vs kind kinds type types break down breakdown into journals journal authors author topics
topic subjects subjects themes theme mesh main mainly focus focused focusing concerning regarding related name
names including include reviews review research original primary editorial editorials correction corrections
erratum errata pmid pubmed id details detail wrote written authored sorted ordered order cancer immunotherapy
field area literature now currently altogether exist exists got anything they them their there's what's as among
least whose give its such""".split())
# Words only the template that handles them understands
_TEMPLATE_WORDS = {
    "trial_counts": frozenset("trials trial clinical phase phases randomized controlled other".split()),
    "affiliation_count": frozenset("""affiliation affiliations affiliated institution institutions university
        universities hospital hospitals center centers centre centres researchers researcher groups group involve
        involves involving mention mentions mentioned include includes contain contains""".split()),
}


def leftovers(question: str, spans: list[str], template_id: str | None = None) -> list[str]:
    """The words of the question that the rules didn't account for."""
    text = f" {_norm(question)} "
    for said in spans:
        text = text.replace(f" {_norm(said)} ", " ")
    extra = _TEMPLATE_WORDS.get(template_id or "", frozenset())
    return [w for w in text.split() if w not in _UNDERSTOOD and w not in extra and not w.isdigit()
            and w not in _NUMBER_WORDS and not re.fullmatch(r"(?:i|ii|iii|iv)", w)]


# --------------------------------------------------------------------------- answers --
@dataclass
class FreeAnswer:
    kind: str                           # small_talk, template, example, none, or error
    text: str                           # the answer, in markdown
    sql: str | None = None              # the SQL that ran, with the values written in
    rows: list[list[Any]] | None = None
    columns: list[str] | None = None
    truncated: bool = False
    matched: str | None = None          # the template's id, or the solved question
    read_as: str | None = None          # how the question was read
    steps: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    seconds: float = 0.0


def _untag(text: Any) -> str:
    """A PubMed title without its inline tags (<i>, <sup>, ...)."""
    return re.sub(r"</?(?:i|b|em|strong|sup|sub|u)>", "", str(text), flags=re.IGNORECASE)


def _md(text: Any) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~:$])", r"\\\1", str(text))


def _years_text(values: dict[str, Any]) -> str:
    first, last = values.get("year_from", YEAR_MIN), values.get("year_to", YEAR_MAX)
    if first == YEAR_MIN and last == YEAR_MAX:
        return ""
    if first == last:
        return f"in {first}"
    if last == YEAR_MAX:
        return f"from {first} on"
    return f"up to {last}" if first == YEAR_MIN else f"from {first} to {last}"


def read_as(template: Template, values: dict[str, Any], said: str | None = None) -> str:
    """How the question was read, in words: 'reviews mainly about melanoma (MeSH: Melanoma), from 2020 on'."""
    v = values
    what = {"review": "reviews", "research": "research articles", "editorial": "editorials",
            "correction": "corrections"}.get(v.get("kind", "any"), "articles")
    topic = v.get("term")
    if topic:
        topic = f"{said} (MeSH: {topic})" if said and _norm(said) != _norm(topic) else f"{topic} (MeSH)"
    head = {
        "count_articles": what, "articles_per_year": f"{what} per year",
        "articles_by_kind": "articles of each kind",
        "top_journals": f"the top {v.get('limit')} journals by number of {what}",
        "top_topics": f"the top {v.get('limit')} main topics of {what}",
        "top_authors": f"the top {v.get('limit')} author names by number of articles",
        "topic_count": f"{what} mainly about {topic}",
        "topic_per_year": f"articles mainly about {topic}, per year",
        "topic_articles": f"the {v.get('limit')} newest {what} mainly about {topic}",
        "mention_count": f"articles that mention “{v.get('words')}” in the title or abstract",
        "mention_search": f"the {v.get('limit')} newest articles that mention “{v.get('words')}”",
        "author_articles": f"the {v.get('limit')} newest articles by authors whose names start with “{v.get('name')}”",
        "article_details": f"article PMID {v.get('pmid')}",
        "affiliation_count": f"articles with an author whose affiliation mentions “{v.get('place')}”",
        "trial_counts": "clinical trial reports of each type",
    }[template.id]
    when = _years_text(values) if any(p.name == "year_from" for p in template.params) else ""
    return f"{head}, {when}" if when else head


def _choose(question: str, known: Knowledge) -> tuple[Template, dict[str, Any], list[str], str | None] | str:
    """(template, its values, how it was chosen, the words that named the topic), or, as a string,
    why no template fits."""
    q = question.lower()
    found_shapes = shapes_of(question)
    for clash in _CLASHES:
        if clash <= set(found_shapes):
            return "it asks for two kinds of answer at once (" + " and ".join(sorted(clash)).replace("_", " ") + ")"
    if len(re.findall(r"\bhow\s+many\b", q)) > 1:
        return "it asks more than one question"
    if re.search(r"\b(?:first|last|senior|corresponding)\s+authors?\b", q):
        return "it asks about one position in the byline, and the templates count any author"
    if journal := journal_named(question, known):
        return f"it names a journal (“{_md(journal)}”), and no template keeps only one journal"
    found_years = years(question)
    if found_years is None:
        return "it names more than one year without a range between them"
    found_kinds = kinds(question)
    found_limit = limit(question)
    found_topics = topics(question, known)
    subject, value, spans, said = None, None, [], None
    if hit := pmid(question):
        subject, value, spans = "pmid", hit[0], [hit[1]]
    elif hit := words(question):
        subject, value, spans = "words", hit[0], [hit[1]]
    elif hit := author(question):
        subject, value, spans = "author", hit[0], [hit[1]]
    elif hit := place(question):
        subject, value, spans = "place", hit[0], [hit[1]]
    elif found_topics:
        if len(found_topics) > 1:
            return "it names more than one topic (" + ", ".join(_md(t) for t, _ in found_topics) + ")"
        term, said = found_topics[0]
        if re.search(rf"\b(?:from|in)\s+(?:the\s+)?{re.escape(said)}\b", _norm(question)) and \
                set(found_shapes) <= {"count"}:   # "articles from Germany": where the authors are
            subject, value, spans, said = "place", term, [said], None
        else:
            subject, value, spans = "topic", term, [said]
            said = _as_written(question, said)
    if subject not in (None, "topic") and any(_norm(s) not in _norm(" ".join(spans)) for _, s in found_topics):
        return "it names a topic as well as " + {"pmid": "an article", "words": "words to look for",
                                                 "author": "an author", "place": "a place"}[subject]
    shape = found_shapes[0] if found_shapes else {"pmid": "details", "author": "list", "words": "list",
                                                  "topic": "list", "place": "count"}.get(subject)
    if shape is None:
        return "it doesn't say what kind of answer it wants: a count, a yearly trend, a top list or a list"
    steps = [f"Read as a **{shape.replace('_', ' ')}** about **{subject or 'all the articles'}**"]

    tid = {("pmid", "details"): "article_details", ("author", "list"): "author_articles",
           ("words", "count"): "mention_count", ("words", "list"): "mention_search",
           ("place", "count"): "affiliation_count", ("topic", "count"): "topic_count",
           ("topic", "per_year"): "topic_per_year", ("topic", "list"): "topic_articles",
           (None, "count"): "count_articles", (None, "per_year"): "articles_per_year"}.get((subject, shape))
    if subject is None and shape == "ranking":
        if re.search(r"\bwhich\s+(?:\d+\s+)?(?:articles|papers|studies)\b", q):
            return "it ranks articles, and the templates rank journals, topics and authors"
        target = re.search(r"\b(?:top|most|leading|prolific|frequent|biggest|largest)\b(?:\s+[\w-]+){0,3}?\s+"
                           r"(journals?|topics?|subjects?|themes?|authors?|researchers?|names?)\b", q)
        noun = target[1] if target else q
        if re.search(r"journal", noun) or (not target and re.search(r"\bwhere\b.*\bpublish", q)):
            tid = "top_journals"
        elif re.search(r"author|researcher|name", noun) or (not target and re.search(r"\bwho\b", q)):
            tid = "top_authors"
        elif re.search(r"topic|subject|theme|mesh", noun):
            tid = "top_topics"
    if subject is None and shape == "breakdown":
        tid = "trial_counts" if re.search(r"\btrials?\b|\bphases?\b", q) else "articles_by_kind"
    if tid is None:
        what = {"pmid": "one article", "words": "words to look for", "author": "one author", "place": "a place",
                "topic": "one topic", None: "all the articles"}[subject]
        return f"no tested template gives a {shape.replace('_', ' ')} for {what}"
    template = BY_ID[tid]
    names = {p.name for p in template.params}

    values: dict[str, Any] = {}
    if subject:
        values[{"pmid": "pmid", "words": "words", "author": "name", "place": "place", "topic": "term"}[subject]] = value
    if tid != "articles_by_kind":                     # there the kinds are the breakdown, not a filter
        if len(found_kinds) > 1:
            return "it names more than one kind of article"
        if found_kinds:
            if "kind" not in names:
                return f"the template for this can't keep only {next(iter(found_kinds))} articles"
            values["kind"] = next(iter(found_kinds))
    first, last = found_years
    if first is not None or last is not None:
        if "year_from" not in names:
            return "the template for this can't filter by year"
        values["year_from"], values["year_to"] = first or YEAR_MIN, last or YEAR_MAX
    if found_limit is not None and "limit" in names:
        values["limit"] = found_limit
    if left := leftovers(question, spans, tid):
        return "these words weren't understood: " + ", ".join(f"“{_md(w)}”" for w in left[:5])
    try:
        bound = template.bind(values)
    except ValueError as e:
        return str(e)
    filled = ", ".join(f"{k} = {_md(repr(v))}" for k, v in values.items()) or "nothing (its defaults)"
    steps.append(f"Tested template **{tid}**, with {filled}")
    return template, bound, steps, said


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+\b", text))


def summarize(template_id: str | None, columns: list[str], rows: list[list[Any]], read: str | None) -> str:
    """One or two sentences about the result, in words."""
    if not rows:
        return f"No articles match: {_md(read)}." if read else "The query found no rows."
    family = BY_ID[template_id].family if template_id else None
    lead = _md(read[0].upper() + read[1:]) if read else ""
    if len(rows) == 1 and len(columns) == 1:
        n = rows[0][0]
        return f"**{n:,}** {_md(read)}." if read and isinstance(n, (int, float)) else f"The answer is **{_md(n)}**."
    if family == "per_year" and columns[:2] == ["year", "articles"]:
        total = sum(r[1] for r in rows)
        peak = max(rows, key=lambda r: r[1])
        span = f"{rows[0][0]}" if len(rows) == 1 else f"{rows[0][0]} to {rows[-1][0]}"
        return (f"{lead}: **{total:,}** in all, in the years {span}. "
                f"The busiest year was {peak[0]}, with {peak[1]:,}.")
    if family == "ranking":
        top = ", ".join(f"**{_md(r[0])}** ({r[1]:,})" for r in rows[:3])
        return f"{lead}: {top}{', ...' if len(rows) > 3 else ''}."
    if family == "breakdown":
        return f"{lead}: " + ", ".join(f"{_md(r[0])} **{r[1]:,}**" for r in rows[:6]) + "."
    if family == "list" and "title" in columns:
        newest = rows[0]
        year = newest[columns.index("year")] if "year" in columns else ""
        return (f"{lead}: **{len(rows)}** found. The newest is *{_md(_untag(newest[columns.index('title')]))}*"
                + (f" ({year})." if year else "."))
    if family == "details" and "title" in columns:
        r = dict(zip(columns, rows[0]))
        return f"PMID {r['pmid']}: *{_md(_untag(r['title']))}* ({r.get('year')}, {_md(r.get('journal') or 'no journal')})."
    return f"**{len(rows):,}** rows."


def _result(result) -> tuple[list[str], list[list[Any]]]:
    return list(result.df.columns), result.df.astype(object).values.tolist()


def answer(question: str, *, store, known: Knowledge, run: Callable, greeting: str = "",
           example_min: float = EXAMPLE_MIN) -> FreeAnswer:
    """Answer one question for free. run(sql, params) runs one query and returns safe_sql's ExecResult."""
    started = time.time()
    question = question.strip()
    if is_small_talk(question):
        return FreeAnswer("small_talk", greeting, steps=["Small talk: answered without a query"],
                          seconds=time.time() - started)

    chosen = _choose(question, known)
    if not isinstance(chosen, str):
        template, values, steps, said = chosen
        read = read_as(template, values, said)
        result = run(template.sql, values)
        if not result.ok:
            return FreeAnswer("error", f"The query couldn't run: {_md(result.error)}", sql=template.display_sql(values),
                              matched=template.id, read_as=read, steps=steps, seconds=time.time() - started)
        columns, rows = _result(result)
        steps.append(f"Ran it read-only: {len(rows):,} row{'s' if len(rows) != 1 else ''}")
        return FreeAnswer("template", summarize(template.id, columns, rows, read), sql=template.display_sql(values),
                          rows=rows, columns=columns, truncated=result.truncated, matched=template.id, read_as=read,
                          steps=steps, seconds=time.time() - started)
    why = chosen

    solved = memory.find_examples(store, question, k=SUGGESTIONS + 2)
    phrasings = memory.find_templates(store, question, k=SUGGESTIONS + 2)
    best = solved[0] if solved else None
    if best and best["score"] >= example_min and _numbers(best["question"]) == _numbers(question):
        result = run(best["sql"], None)
        steps = [f"No template fits: {why}",
                 f"Solved question, {best['score']:.0%} the same: “{_md(best['question'])}”"]
        if result.ok:
            columns, rows = _result(result)
            steps.append(f"Ran its SQL read-only: {len(rows):,} row{'s' if len(rows) != 1 else ''}")
            text = (f"From the solved question “{_md(best['question'])}”: "
                    + summarize(None, columns, rows, None))
            return FreeAnswer("example", text, sql=best["sql"], rows=rows, columns=columns, truncated=result.truncated,
                              matched=best["question"], steps=steps, seconds=time.time() - started)

    offers = sorted([(e["score"], e["question"]) for e in solved]
                    + [(t["score"], t["closest_phrasing"]) for t in phrasings], reverse=True)
    suggestions: list[str] = []
    for _, text in offers:
        if text.strip().lower() != question.lower() and text not in suggestions:
            suggestions.append(text)
        if len(suggestions) == SUGGESTIONS:
            break
    return FreeAnswer("none", "No tested question fits this one, so there is no answer rather than a guess.",
                      steps=[f"No template fits: {why}", "No solved question is close enough"],
                      suggestions=suggestions, seconds=time.time() - started)
