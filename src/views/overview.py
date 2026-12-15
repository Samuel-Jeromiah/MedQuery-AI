"""Page 1, Overview: the problem, the approach and the architecture, then a note on how this demo
answers without calling the API."""
import streamlit as st

from agent.examples import EXAMPLES
from agent.templates import TEMPLATES
from ui import architecture, components, data, flows

PROBLEMS = (
    (":material/search_off:", "Keyword search can't count",
     "\"How many reviews mention PD-L1 each year?\" needs counting and filtering across every "
     "article, not a list of matches."),
    (":material/psychology_alt:", "Chatbots guess numbers",
     "Ask a language model for a count and you get a plausible number, not the one in the data."),
    (":material/database:", "SQL is exact, but not easy",
     "It takes someone who knows the tables, and SQL written by a model must be safe and cheap to run."),
)

APPROACH = (
    (":material/cloud_download:", "Data",
     "PubMed's API, through a restartable ETL, into Postgres on Neon: 6 tables, refreshed with "
     "only what changed."),
    (":material/shield:", "Safety",
     "Every query is checked, then run by a read-only user with a 5-second limit."),
    (":material/menu_book:", "Knowledge",
     f"{len(TEMPLATES)} tested query templates, {len(EXAMPLES)} solved questions, the schema and "
     "PubMed's naming rules, found by meaning."),
    (":material/smart_toy:", "Agent",
     "A Claude agent: tested templates first, then a supervisor that writes SQL, fixes errors and "
     "asks when unsure. Measured on the Results page."),
)

LAYERS = (
    (":material/description:", "The prompt",
     "The agent is told the rules: one read-only SELECT over the 6 PubMed tables."),
    (":material/rule:", "The SQL guard",
     "sqlglot parses the SQL and allows exactly one SELECT on the 6 tables, with no risky functions "
     "(pg_sleep, set_config, ...). The SQL rebuilt by that check is what runs."),
    (":material/lock:", "A read-only user",
     "It runs as `medquery_ro`, which can only read those 6 tables, inside a read-only transaction."),
    (":material/timer:", "A time limit",
     "A 5-second statement timeout stops any runaway query."),
)

STACK = ("Python", "Biopython", "Postgres (Neon)", "pgvector", "SQLAlchemy", "sqlglot", "LangGraph",
         "Claude (Anthropic SDK)", "fastembed", "Streamlit")

try:
    stats = data.stats()
except Exception:
    stats = {}


def tile(col, label: str, key: str, icon: str) -> None:
    value = stats.get(key)
    col.metric(label, f"{value:,}" if value is not None else "n/a", border=True, icon=icon)


with components.page():
    components.header(1, "Overview", "MedQuery answers plain-English questions about cancer immunotherapy "
                                     "research on PubMed, with SQL that runs safely on the real data.")
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, "Articles", "articles", ":material/article:")
    tile(t2, "Journals", "journals", ":material/menu_book:")
    tile(t3, "Authors", "authors", ":material/group:")
    tile(t4, "MeSH topics", "mesh", ":material/sell:")

    st.space("medium")
    st.header("The problem", anchor=False)
    components.cards(PROBLEMS)

    st.space("medium")
    st.header("The approach", anchor=False)
    components.cards(APPROACH, numbered=True)

    st.space("medium")
    st.header("The architecture", anchor=False)
    st.subheader("The system", anchor=False)
    architecture.show(*flows.system(stats.get("articles")))

    st.space("small")
    st.subheader("How a question is answered", anchor=False)
    st.markdown("The agent's steps, as in its LangGraph graph. A test checks this drawing against the "
                "graph in the code.")
    flows.flow("agent_question", *flows.agent_question(), default="route_template")

    st.space("small")
    with st.container(border=True, key="demo_note"):
        st.markdown(":material/info: **Note: this demo doesn't call the Claude API**")
        st.markdown(f"So that trying it costs nothing, the Explore page answers without Claude. It matches each "
                    f"question to the same {len(TEMPLATES)} tested templates and {len(EXAMPLES)} solved "
                    "questions the agent uses, and the SQL runs through the same safety layers. A question "
                    "they can't fully answer gets close suggestions instead of a guess. The architecture above "
                    "is MedQuery as built, and the Results page measures that agent.")
        with st.expander("How the demo answers without the API"):
            flows.flow("free_question", *flows.free_question(), default="read")

    st.space("medium")
    st.header("Safety in four layers", anchor=False)
    st.markdown("A query has to pass all four before it reaches the data, whether a template or the agent "
                "wrote it.")
    components.cards(LAYERS, numbered=True)

    st.space("medium")
    st.header("Built with", anchor=False)
    st.markdown(" ".join(f":primary-badge[{name}]" for name in STACK))

    st.space("small")
    components.next_link(1)
