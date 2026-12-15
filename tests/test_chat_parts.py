"""Offline tests for the chat's parts: guest ids, feedback and the review queue."""
import pytest
from langgraph.store.memory import InMemoryStore

from ui import session
from agent import memory, telemetry
from fakes import word_embed


@pytest.fixture
def store():
    s = InMemoryStore(index={"dims": 64, "embed": word_embed, "fields": ["text"]})
    memory.load_knowledge(s)
    return s


def test_guests_are_marked_in_telemetry_ids():
    assert session.telemetry_key("guest:abc").startswith("guest:")
    assert len(session.telemetry_key("google:sam@example.com")) == 24
    assert "sam" not in session.telemetry_key("google:sam@example.com")


def test_feedback_is_up_or_down_only():
    with pytest.raises(ValueError):
        telemetry.set_feedback(1, 0, engine=object())


def test_a_thumbs_up_waits_for_review_before_it_becomes_an_example(store):
    question = "How many articles mention durvalumab since 2019?"
    sql = "SELECT COUNT(*) FROM articles WHERE abstract ILIKE '%durvalumab%' AND year >= 2019"
    memory.queue_for_review(store, "41", question=question, sql=sql, answer="64 articles.")
    assert [i.key for i in memory.review_queue(store)] == ["41"]
    assert question not in [e["question"] for e in memory.find_examples(store, question, k=40)]
    memory.approve(store, "41")
    assert memory.review_queue(store) == []
    assert memory.find_examples(store, question, k=40)[0]["question"] == question
    memory.load_knowledge(store)                          # reloading the seed examples keeps it
    assert question in [e["question"] for e in memory.find_examples(store, question, k=40)]


def test_rejecting_removes_from_the_queue(store):
    memory.queue_for_review(store, "7", question="q", sql="SELECT 1", answer="a")
    memory.reject(store, "7")
    assert memory.review_queue(store) == []
    with pytest.raises(KeyError):
        memory.approve(store, "7")
