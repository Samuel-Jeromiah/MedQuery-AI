# MedQuery-AI

**Try it live:** <https://medquery-ai-b3nzsienpzdyqbvzrinnkf.streamlit.app> (continue as a
guest; the demo is free and doesn't call Claude, see
[A note on the live demo](#a-note-on-the-live-demo)).

Ask plain-English questions about biomedical literature and get answers backed
by real SQL - not vibes. MedQuery-AI loads 27,597 **PubMed** articles on cancer
immunotherapy into **Postgres**, and a **Claude agent** built with **LangGraph**
answers questions with **checked, read-only SQL** over that data: tested
templates first, otherwise an agent that writes SQL, runs it, and fixes it when
the database complains. A 20-question gold set measures it on three Claude models.

> **What it is (and isn't):** this is *agentic text-to-SQL*, not vector RAG.
> Questions like *"how many articles per year"* or *"top 5 journals"* need exact
> counting and filtering, which SQL does and embeddings don't. Embeddings only
> help find similar solved questions and templates; every number in an answer
> comes from a query that ran.

| Component | Detail |
|---|---|
| Data source | PubMed E-utilities (`Esearch` + `Efetch`) via Biopython |
| Storage | Postgres (Neon): 6 normalized tables plus an `etl_runs` log; re-runs update changed articles |
| LLM | **Claude** (Anthropic SDK) in a LangGraph agent: Opus 5.5, Sonnet 5.5 or Haiku 5.5 |
| UI | Streamlit: a sign-in page (Google or guest), then Overview (the story and architecture), Explore (questions and article browsing) and Results (the evaluation, computed live) |
| Safety | sqlglot SQL check + read-only database user + read-only transaction + 5s statement timeout |

## Architecture

```
PubMed API  --Esearch/Efetch--►  ETL (src/etl.py)  --►  Neon Postgres
                                  chunks of 500, upserts  public: 6 PubMed tables + etl_runs
                                                          agent:  memory, checkpoints, telemetry, ledger
                                                                │
                          Streamlit UI: Browse  ◄---------------┤  (fixed, parameterized SQL)
                          Streamlit UI: Ask (chat)  ◄--► Claude agent (below)
```

The agent ([src/agent/graph.py](src/agent/graph.py)), one LangGraph `StateGraph`:

```
question ─► load_context ─► route_template ──(a tested template fits)──► answer_template ─► persist
             preferences      │  shortlist by meaning (fastembed + pgvector),     values bound,
                              │  then Claude Haiku checks the fit, fills blanks   read-only run
                              ▼
                        manage_context ─► supervisor (Claude: Opus, Sonnet or Haiku) ⇄ tools (12)
                        earlier turns,        │   generate_sql  SQL writer: schema, rules, 5 closest examples
                        summarized            │   execute_sql   sql_guard ─► medquery_ro (read-only, 5 s)
                                              │   + find_examples, get_schema, ask_user, save_preference, ...
                                              ├─► clarify: pauses for the user's answer (interrupt)
                                              ▼
                                           persist: the user's memory, a telemetry row
```

Every Claude call goes through one connection ([src/agent/claude.py](src/agent/claude.py))
that caches the stable prompt, handles refusals, records the exact cost of each
call in a ledger, and refuses any call that could pass a hard budget.

The UI: [src/app.py](src/app.py) is the sign-in gate and the navigation, each page is one
script in [src/views/](src/views/), the shared parts are in [src/ui/](src/ui/), and the look
is [src/.streamlit/config.toml](src/.streamlit/config.toml).

## Why it's interesting

- **Templates first, an agent for the rest.** Frequent question shapes are answered
  by 15 tested SQL templates: a meaning-based shortlist, then Claude Haiku checks the
  fit and fills the blanks. Anything else goes to a supervisor agent with 12 tools.
  It writes SQL with the schema, PubMed rules (PD-L1 is the MeSH term
  "B7-H1 Antigen") and the 5 most similar solved questions, runs it, and on a database
  error sends back the question, the failed SQL and the error, up to 3 runs. It asks
  one clarifying question when a request is truly ambiguous ("which Wang?"), and it
  remembers each user's past questions and preferences.
- **Measured, not assumed.** A 20-question gold set, scored by comparing result rows,
  compares three models, two setups each, and a ladder of improvements on one model
  (see Results).
- **Costs under control.** Prompt caching, a per-call ledger, a hard budget, and tests
  that run against a fake Claude for free.
- **Defense in depth on the query path.** Even if the model misbehaves:
  (1) the prompt constrains it; (2) `sql_guard.validate_sql` parses the SQL with
  sqlglot and allows one `SELECT` that reads only the 6 PubMed tables, with no
  risky functions (`pg_sleep`, `set_config`, `query_to_xml`, ...), and the SQL
  regenerated from that check is what runs; (3) `safe_sql.safe_execute`, the only
  way model-written SQL reaches the database, runs it as `medquery_ro`, a user
  that can read only those 6 tables, in a read-only transaction; and (4) a
  5-second `statement_timeout` stops runaway queries.
- **Restartable, incremental ETL.** PubMed returns at most 10,000 IDs per search,
  so `etl.py` splits big searches into date ranges, then works in chunks of 500,
  each saved in its own transaction (a failed chunk never undoes the others).
  Temporary PubMed errors are retried, a record fingerprint means re-runs rewrite
  only articles that changed, `--since last` fetches only what PubMed changed, and
  every run is logged in `etl_runs`.
- **3NF schema + trigram index.** Junction tables for authors/MeSH, plus a
  `pg_trgm` GIN index for fast `ILIKE` keyword search.

## Results

Measured on 20 gold questions the agent never sees ([evals/gold_set.py](evals/gold_set.py):
6 easy, 8 medium, 6 hard). An answer is right when its result rows match the gold SQL's rows
([evals/scoring.py](evals/scoring.py)): row order, column names and extra columns don't matter;
a missing column, a different number of rows or any different value does.

| Setup | Right | Cost per question | Median time |
|---|---|---|---|
| Claude Haiku 5.5, one SQL call | 19/20 | $0.0002 | 1.9 s |
| Claude Haiku 5.5, agent | 19/20 | $0.0009 | 10.2 s |
| Claude Sonnet 5.5, one SQL call | 20/20 | $0.0041 | 2.1 s |
| Claude Sonnet 5.5, agent | 20/20 | $0.0077 | 9.6 s |
| Claude Opus 5.5, one SQL call | 20/20 | $0.0081 | 2.3 s |
| Claude Opus 5.5, agent | 20/20 | $0.0166 | 11.3 s |

A ladder of improvements, on Haiku. Each step adds one thing to the step before it:

| The SQL writer gets | Right |
|---|---|
| the schema (with column meanings and real sample values) | 20/20 |
| + the PubMed rules and glossary | 20/20 |
| + the same 5 examples for every question | 20/20 |
| + the 5 closest examples instead | 19/20 |
| + retries with the database's own error | 19/20 |
| the full agent | 19/20 |

What the numbers say:
- **Precise questions don't need an agent.** The gold questions are unambiguous on purpose,
  and the schema the model sees already carries column meanings and real values, so one SQL
  call scores as well as the agent in a fifth of the time and at a fraction of the cost. The
  agent earns its cost on what this set doesn't test: follow-ups, clarifying questions ("which
  Wang?"), recovering from SQL errors, and remembering each user's questions and preferences.
- **The first agent run scored 17/20 on Haiku.** The template check picked templates of the
  wrong shape: a per-year table for "how many", a top-10 list for one topic's count. Two
  changes fixed it: the check names the shape the question wants before picking, and checks that
  the template's rows answer the question, or hands it to the agent. Measured on practice
  questions only ([evals/practice.py](evals/practice.py)), shape traps went from 4/8 to 6/8;
  on the gold set, 17/20 became 19/20.
- **Retrieved examples can mislead.** Haiku's one remaining miss: the 5 closest examples were
  all per-year questions, so it wrote a per-year query for a total (its sentence still gave the
  right 2,022). Sonnet and Opus didn't copy the pattern.
- **Cost.** The evaluation cost $1.02. Everything (building, testing, the pilot, the demos and
  the evaluation) cost $1.56 of a $5 budget, per the ledger in `agent.spend_ledger`.

All tables: [evals/results/summary.md](evals/results/summary.md). To reproduce (about $1):
```bash
python evals/run_eval.py --models haiku --modes ladder one_pass agent
python evals/run_eval.py --models sonnet opus --modes one_pass agent
python evals/report.py
```

## A note on the live demo

So that trying it costs nothing, the live demo
(<https://medquery-ai-b3nzsienpzdyqbvzrinnkf.streamlit.app>) doesn't call the Claude API.
Everything above describes the agent as built and measured. In the demo, **Ask** answers
from the agent's own tested pieces, with no AI call:

- [src/free_answer.py](src/free_answer.py) uses rules to read a question's shape (a count,
  a yearly trend, a top list, a list), its subject (a MeSH topic, words, an author, a
  place) and its filters (years, kind, how many), then fills one of the 15 tested
  templates. A solved question answers only when it is nearly the same question, with the
  same numbers.
- The SQL runs through the same safety layers as the agent's.
- When part of a question would be left out (a filter it can't apply, a second topic, a
  journal, a word it doesn't know), it declines and offers close questions instead of
  guessing. On the gold set it answers 8 of 20, all 8 right, and declines the other 12;
  a live test keeps every answer it gives right.
- So the app needs no `ANTHROPIC_API_KEY`, can't spend Claude credits, and has no question
  limits.

## Run it

You need a free **Neon** account (Postgres). The app itself runs without a Claude key; a
**Claude API** key (pay as you go) is needed only for the agent, the evaluation and the
scripts that test them. The whole build, tests and evaluation cost under $5.

### 1. Configure
```bash
cp .env.example .env       # then fill in the values below
```
- `DATABASE_URL` - your Neon connection string, from the **Connect** button in Neon
  (`postgresql://user:pass@host/neondb?sslmode=require`). SQLAlchemy 2.1 connects with
  psycopg 3 by default, so the plain `postgresql://` form works.
- `PUBMED_EMAIL` - NCBI requires an email with every API call
- `DATABASE_URL_READONLY` - leave blank: `scripts/setup_agent_db.py` (step 3)
  creates the read-only user and fills it in. Ask and the agent won't run any SQL
  without it.
- `ANTHROPIC_API_KEY` - only for the agent and the evaluation: a key from the Claude
  Console (<https://platform.claude.com>). On your own machine, `ant auth login` works
  instead of a key.

### 2. The schema
Nothing to do: `etl.py` runs [`sql/schema.sql`](sql/schema.sql) at the start of
every load. It creates the 6 tables, the `etl_runs` log, the indexes and the
`pg_trgm` extension, and upgrades older databases. It's safe to re-run, and you
can also run it yourself in Neon's SQL editor. *(Its `GRANT` lines are for the
roles in [`sql/setup_db.sql`](sql/setup_db.sql), which is for a local Postgres
only; `etl.py` skips them when those roles don't exist.)*

### 3. Install + load
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/etl.py               # every article on PUBMED_TOPIC (about 27,600 for the default)
python src/etl.py --max 200     # or a quick sample: the 200 most relevant
python src/etl.py --since last  # later: only what PubMed added or changed since the last full run
python scripts/setup_agent_db.py  # once, after the first load: the read-only user for Ask and the agent
python scripts/load_knowledge.py  # the agent's memory and knowledge (free: embeddings run locally)
```
Each run prints its progress chunk by chunk and writes a row to `etl_runs`.
`setup_agent_db.py` creates the `agent` schema and the user `medquery_ro`
(SELECT on the 6 PubMed tables only, read-only by default, 5-second limit,
5 connections), then writes `DATABASE_URL_READONLY` into `.env`. The password is
random and never shown. Running it again gives the user a new password.

### 4. Launch
```bash
streamlit run src/app.py
```
It opens on a sign-in page: sign in with Google, or continue as a guest. The demo doesn't
call Claude ([A note on the live demo](#a-note-on-the-live-demo)), so the app doesn't need
`ANTHROPIC_API_KEY`: only the evaluation and the scripts that test the agent do.

### 5. Google sign-in (optional)
The app works without it: guests can use every page. To let people sign in with Google:
1. In the [Google Cloud Console](https://console.cloud.google.com), create a project.
   (The console first asks you to turn on 2-Step Verification for your Google account.)
2. Under **Google Auth Platform**, fill in **Branding** (app name and support email),
   set **Audience** to External, and add yourself as a test user.
3. Under **Clients**, create a client of type **Web application**. Put
   `http://localhost:8501/oauth2callback` under **Authorized redirect URIs**, not under
   *Authorized JavaScript origins* (that one takes only `http://localhost:8501`, or nothing).
   Copy the client secret when it's shown: Google won't show it again. Changes can take
   a few minutes to apply.
4. Put its client ID and secret in `.streamlit/secrets.toml` (never committed):
   ```toml
   [auth]
   redirect_uri = "http://localhost:8501/oauth2callback"
   cookie_secret = "any long random string"
   client_id = "....apps.googleusercontent.com"
   client_secret = "..."
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```
5. Restart the app: **Sign in with Google** on the sign-in page now works. Sign in from a
   normal browser tab at `http://localhost:8501` (Streamlit's sign-in doesn't work inside an
   embedded frame, and `127.0.0.1` won't match the redirect URI).

### Tests
```bash
pip install -r requirements-dev.txt
pytest                          # offline: no network or database needed
MEDQUERY_LIVE=1 pytest          # adds the live checks: tries to break out of the read-only user,
                                # and runs every template, example and gold answer on the database
python scripts/check_models.py  # one live Claude check per model (about $0.10, recorded in the ledger)
python scripts/pilot.py         # 3 questions through the whole agent on each model (about $0.16)
```

### Browse the database from a terminal
```bash
python scripts/db_shell.py      # pgcli on the database in .env, read-only by default
```
Inside it, `\dt` lists the tables, `\d articles` shows a table's columns, any
`SELECT` runs a query, and `\q` quits. Add `--write` only when you mean to change data.

### Review thumbs-up answers
```bash
python scripts/review_feedback.py               # what's waiting
python scripts/review_feedback.py approve 15    # becomes an example for the SQL writer
```

## Deploy (free) - Streamlit Community Cloud

The live demo runs this way: <https://medquery-ai-b3nzsienpzdyqbvzrinnkf.streamlit.app>

1. Load the database once from your machine (steps 1 to 3 above: `etl.py`,
   `setup_agent_db.py` and `load_knowledge.py`).
2. On <https://share.streamlit.io>, sign in with GitHub and create an app from this
   repo: branch `release`, main file `src/app.py`.
3. Under **Advanced settings**, pick Python 3.12 or newer, and paste the two database
   strings into **Secrets**:
   ```toml
   DATABASE_URL = "postgresql://..."
   DATABASE_URL_READONLY = "postgresql://..."
   ```
   Leave `ANTHROPIC_API_KEY` out: the demo doesn't call Claude
   ([A note on the live demo](#a-note-on-the-live-demo)), so the deployment can't spend
   Claude credits. For Google sign-in, also add the `[auth]` section with the deployed
   app's `/oauth2callback` URL, and add that URL to the Google client's redirect URIs.
   Without it, visitors continue as guests and can use every page.
4. Deploy. Every push to `release` updates the app.

> An app nobody has opened for a while goes to sleep; the next visit wakes it, which
> can take a minute.

## Using the UI

Try it at <https://medquery-ai-b3nzsienpzdyqbvzrinnkf.streamlit.app>. The app opens on a
sign-in page: **Sign in with Google** (your recent questions are kept between visits) or
**Continue as guest**. Then three pages, in order:

1. **Overview** - the problem, the approach, the full architecture (three lanes: the data
   pipeline; the UI and its LangGraph agent - Browse, the template router, the supervisor
   and its 12 tools, the SQL writer, Claude, the spend ledger, memory, the safety layers and
   telemetry; and the evaluation; a panel under each lane says what its parts do, and a
   click on any part switches the panel to it), the agent's steps as a clickable flow
   (checked against the real graph), a note on how this demo answers without calling the
   API, and the four safety layers.
2. **Explore** - two modes:
   - **Ask a question** - answers in plain English, from tested SQL on the real data (in
     this demo without calling Claude: [A note on the live demo](#a-note-on-the-live-demo)).
     Each answer is a card with what answered it, tabs for the rows (with a CSV), the SQL
     and how the question was read, and a thumbs up or down. When nothing fits, the card
     says so and offers close questions it can answer.
     Beside the chat: New chat and your recent questions (ask again).
   - **Browse articles** - search titles and abstracts (`ILIKE`, trigram index), filter by
     years, journals and kind, and click a row to read the article beside the table: links to
     PubMed, the DOI and the free full text, its main MeSH topics, keywords, authors and the
     abstract. Or look up a PMID.
3. **Results** - the evaluation: every model and setup, cost and time charts, the ladder,
   the template-check fix, question by question, and the total Claude spend. It is
   computed live from `evals/results/*.jsonl` (with the same code that writes
   `summary.md`) and the spend ledger.

The account chip at the top right shows who you are, and signs you in or out.

**Try:** *"What are the most common main topics in reviews since 2022?"* ·
*"How many articles about CAR-T cells came out each year since 2015?"* ·
*"How many articles mention pembrolizumab since 2018?"* ·
*"Show the newest articles by Laurence Zitvogel"*

## Schema

```sql
journals(id PK, name UNIQUE)
authors(id PK, full_name UNIQUE)
mesh_terms(id PK, term UNIQUE)
articles(pmid PK, title, abstract, year, journal_id -> journals,
         kind, pub_types[], pub_date, doi, pmc_id, keywords[], language,
         record_hash, created_at, updated_at)
article_authors(article_id -> articles, author_id -> authors, position, affiliation)
article_mesh(article_id -> articles, mesh_id -> mesh_terms, is_major)
etl_runs(id PK, started_at, finished_at, status, topic, mode, found, fetched,
         inserted, updated, unchanged, skipped, failed_chunks, error)
```

`kind` is research, review, editorial or correction, worked out from PubMed's
publication types.

## Stack

Python · Biopython · SQLAlchemy · Postgres (Neon, pgvector) · Streamlit · Altair ·
Claude (Anthropic SDK) · LangGraph · fastembed · sqlglot
