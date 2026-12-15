"""The agent's memory, in the `agent` schema of the same Neon database. The read-only user that
runs model-written SQL can't see that schema.

- Checkpoints (LangGraph PostgresSaver): each chat thread's state, so a conversation survives a
  restart and a clarifying question can wait for its answer.
- A store searched by meaning (LangGraph PostgresStore with pgvector). Texts are embedded locally
  and for free with fastembed (BAAI/bge-small-en-v1.5: 384 numbers per text, compared by cosine):
    ("knowledge", "templates")   one entry per template phrasing, for the template router
    ("knowledge", "examples")    the seed examples, shown to the SQL writer
    ("users", <id>, "queries")   each user's past questions, SQL and answers
    ("users", <id>, "profile")   each user's saved preferences (keys from a fixed list)
  User ids are stored hashed, so no email address ends up in the database.

Set it up once with `python scripts/load_knowledge.py`, which also loads the templates and examples.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache

from db import ROOT

TEMPLATES_NS = ("knowledge", "templates")
EXAMPLES_NS = ("knowledge", "examples")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DIMS = 384

_model = None
_model_lock = threading.Lock()


# ------------------------------------------------------------- embeddings --
def embed_texts(texts: list[str]) -> list[list[float]]:
    """384 numbers per text, computed on this machine (the model downloads once, about 70 MB)."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from fastembed import TextEmbedding
                _model = TextEmbedding(EMBED_MODEL, cache_dir=str(ROOT / ".cache" / "fastembed"))
    return [v.tolist() for v in _model.embed(list(texts))]


# Exact search ("flat", no ANN index): the store is small, and an HNSW index can cut results short.
INDEX = {"dims": DIMS, "embed": embed_texts, "fields": ["text"], "distance_type": "cosine",
         "ann_index_config": {"kind": "flat"}}


# ------------------------------------------------------- store and threads --
def _conninfo() -> str:
    from sqlalchemy.engine import make_url
    url = make_url(os.environ["DATABASE_URL"]).set(drivername="postgresql")
    return url.render_as_string(hide_password=False)


@lru_cache(maxsize=1)
def _pool():
    """Owner connections with search_path set to the agent schema, checked before each use
    (Neon closes idle connections when the database sleeps)."""
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    def configure(conn):
        conn.execute("SET search_path TO agent, public")

    pool = ConnectionPool(_conninfo(), min_size=1, max_size=4, open=True, configure=configure,
                          check=ConnectionPool.check_connection,
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    atexit.register(pool.close)  # close it while Python can still stop the pool's threads
    return pool


@lru_cache(maxsize=1)
def get_store():
    from langgraph.store.postgres import PostgresStore
    return PostgresStore(_pool(), index=INDEX)


@lru_cache(maxsize=1)
def get_checkpointer():
    from langgraph.checkpoint.postgres import PostgresSaver
    return PostgresSaver(_pool())


def setup() -> None:
    """Create LangGraph's tables (and the pgvector extension) inside the agent schema. Safe to re-run."""
    get_store().setup()
    get_checkpointer().setup()
    with _pool().connection() as conn:  # a store set up before INDEX said "flat" still has an HNSW index
        conn.execute("DROP INDEX IF EXISTS agent.store_vectors_embedding_idx")


# -------------------------------------------------------------- knowledge --
def _items(store, namespace: tuple[str, ...]) -> list:
    return store.search(namespace, limit=10_000)


def load_knowledge(store) -> dict[str, int]:
    """Put every template phrasing and seed example into the store, and drop entries that were removed."""
    from agent.examples import EXAMPLES
    from agent.templates import TEMPLATES
    wanted: dict[tuple[tuple[str, ...], str], dict] = {}
    for t in TEMPLATES:
        for i, phrasing in enumerate(t.phrasings):
            wanted[(TEMPLATES_NS, f"{t.id}:{i}")] = {"text": phrasing, "template": t.id}
    for ex in EXAMPLES:
        key = hashlib.sha1(ex.question.encode()).hexdigest()[:16]
        wanted[(EXAMPLES_NS, key)] = {"text": ex.question, "sql": ex.sql}
    for ns in (TEMPLATES_NS, EXAMPLES_NS):
        for item in _items(store, ns):
            # only this exact namespace: approved feedback lives under EXAMPLES_NS + ("approved",)
            if tuple(item.namespace) == ns and (ns, item.key) not in wanted:
                store.delete(ns, item.key)
    for (ns, key), value in wanted.items():
        store.put(ns, key, value)
    return {"template phrasings": sum(1 for ns, _ in wanted if ns == TEMPLATES_NS),
            "examples": sum(1 for ns, _ in wanted if ns == EXAMPLES_NS)}


def find_templates(store, question: str, k: int = 3) -> list[dict]:
    """The router's shortlist, best first: the k templates whose phrasings are closest in meaning
    to the question, plus the rest of the closest one's family."""
    best: dict[str, dict] = {}
    for hit in store.search(TEMPLATES_NS, query=question, limit=200):
        tid = hit.value["template"]
        if tid not in best or hit.score > best[tid]["score"]:
            best[tid] = {"template": tid, "score": round(hit.score, 3), "closest_phrasing": hit.value["text"]}
    return shortlist(list(best.values()), k)


def shortlist(scored: list[dict], k: int = 3) -> list[dict]:
    """Top k by score, plus the other members of the top one's family. Meaning alone can't tell
    "articles per year" from "articles about X per year"; the fit check that follows can."""
    from agent.templates import BY_ID
    ranked = sorted(scored, key=lambda h: -h["score"])
    if not ranked:
        return []
    family = BY_ID[ranked[0]["template"]].family
    return ranked[:k] + [h for h in ranked[k:] if BY_ID[h["template"]].family == family]


def find_examples(store, question: str, k: int = 5) -> list[dict]:
    """The k examples closest in meaning to the question, best first: the seed examples plus
    thumbs-up answers that passed review (EXAMPLES_NS + ("approved",))."""
    return [{"question": h.value["text"], "sql": h.value["sql"], "score": round(h.score, 3)}
            for h in store.search(EXAMPLES_NS, query=question, limit=k)]


# ------------------------------------------------- feedback review queue --
REVIEW_NS = ("review", "feedback")
APPROVED_NS = EXAMPLES_NS + ("approved",)


def queue_for_review(store, key: str, *, question: str, sql: str, answer: str) -> None:
    """A thumbs-up answer waits here. It becomes an example only after someone approves it."""
    store.put(REVIEW_NS, key, {"question": question, "sql": sql, "answer": answer[:2000],
                               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, index=False)


def review_queue(store) -> list:
    return sorted(_items(store, REVIEW_NS), key=lambda item: item.value["at"])


def approve(store, key: str) -> dict:
    """Move one reviewed answer into the examples the SQL writer sees."""
    item = store.get(REVIEW_NS, key)
    if item is None:
        raise KeyError(f"nothing waiting for review under {key!r}")
    store.put(APPROVED_NS, key, {"text": item.value["question"], "sql": item.value["sql"]})
    store.delete(REVIEW_NS, key)
    return item.value


def reject(store, key: str) -> None:
    store.delete(REVIEW_NS, key)


# ---------------------------------------------------------- user memory --
def user_namespace(user_id: str, kind: str) -> tuple[str, ...]:
    return ("users", hashlib.sha256(user_id.encode()).hexdigest()[:24], kind)


def remember_query(store, user_id: str, *, question: str, sql: str | None, answer: str, ok: bool) -> str:
    key = uuid.uuid4().hex
    store.put(user_namespace(user_id, "queries"), key,
              {"text": question, "sql": sql, "answer": answer[:2000], "ok": ok,
               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return key


def past_queries(store, user_id: str, query: str, k: int = 5) -> list[dict]:
    hits = store.search(user_namespace(user_id, "queries"), query=query, limit=k)
    return [{"question": h.value["text"], "sql": h.value["sql"], "answer": h.value["answer"],
             "ok": h.value["ok"], "asked_at": h.value["at"], "score": round(h.score, 3)} for h in hits]


def recent_queries(store, user_id: str, n: int = 8) -> list[dict]:
    """The user's latest questions, newest first, each question once."""
    items = sorted(_items(store, user_namespace(user_id, "queries")), key=lambda i: i.value["at"], reverse=True)
    out: list[dict] = []
    seen: set[str] = set()
    for item in items:
        question = item.value["text"]
        if question.strip().lower() in seen:
            continue
        seen.add(question.strip().lower())
        out.append({"question": question, "ok": item.value["ok"], "asked_at": item.value["at"]})
        if len(out) == n:
            break
    return out


def _year_range(v: str) -> str:
    m = re.fullmatch(r"\s*(\d{4})\s*-\s*(\d{4})\s*", v)
    if not m or not 1900 <= int(m[1]) <= int(m[2]) <= 2100:
        raise ValueError("year_range must look like 2015-2025")
    return f"{m[1]}-{m[2]}"


def _row_limit(v: str) -> str:
    if not v.strip().isdigit() or not 5 <= int(v) <= 100:
        raise ValueError("row_limit must be a number from 5 to 100")
    return str(int(v))


def _one_of(*choices: str):
    def check(v: str) -> str:
        if v.strip().lower() not in choices:
            raise ValueError(f"must be one of: {', '.join(choices)}")
        return v.strip().lower()
    return check


PREFERENCES = {
    "year_range": ("Default years when a question gives none, as FROM-TO, such as 2015-2025.", _year_range),
    "row_limit": ("How many rows a list shows, from 5 to 100.", _row_limit),
    "article_kind": ("Only this kind of article unless a question says otherwise: research, review, "
                     "editorial or correction.", _one_of("research", "review", "editorial", "correction")),
    "answer_style": ("brief or detailed answers.", _one_of("brief", "detailed")),
    "english_only": ("yes to count only articles in English.", _one_of("yes", "no")),
}


def get_profile(store, user_id: str) -> dict[str, str]:
    return {item.key: item.value["value"] for item in _items(store, user_namespace(user_id, "profile"))}


def save_preference(store, user_id: str, key: str, value: str) -> str:
    if key not in PREFERENCES:
        raise ValueError(f"unknown preference {key!r}; keys: {', '.join(PREFERENCES)}")
    clean = PREFERENCES[key][1](str(value))
    store.put(user_namespace(user_id, "profile"), key, {"value": clean}, index=False)
    return clean


def remove_preference(store, user_id: str, key: str) -> bool:
    existed = key in get_profile(store, user_id)
    store.delete(user_namespace(user_id, "profile"), key)
    return existed


def forget_user(store, user_id: str) -> None:
    """Delete everything stored for one user (their past queries and preferences)."""
    for kind in ("queries", "profile"):
        ns = user_namespace(user_id, kind)
        for item in _items(store, ns):
            store.delete(ns, item.key)
