"""Test doubles for the agent: a fake Anthropic client, a fake ledger and a free embedding.

The fake client returns real SDK message objects, so the code under test reads them exactly
as it reads the API's. Nothing here calls the network or costs money.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from types import SimpleNamespace

from anthropic.types import Message
from anthropic.types.beta import BetaMessage


def message(body: dict, *, content: list[dict], stop_reason: str = "end_turn", usage: dict | None = None,
            stop_details: dict | None = None):
    """A response for a request body, of the class the real endpoint would return."""
    data = {"id": "msg_fake", "type": "message", "role": "assistant", "model": body["model"],
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, **(usage or {})}}
    if stop_details:
        data["stop_details"] = stop_details
    return (BetaMessage if "betas" in body else Message).model_validate(data)


def text(value: str, **kw):
    return lambda body: message(body, content=[{"type": "text", "text": value}], **kw)


def json_reply(value: dict, **kw):
    return text(json.dumps(value), **kw)


_ids = iter(range(1, 10_000))


def tool_call(name: str, tool_input: dict, *more: tuple[str, dict], **kw):
    """A reply with a thinking block and one or more tool calls, each with its own id."""
    calls = [(name, tool_input), *more]
    return lambda body: message(body, stop_reason="tool_use", content=[
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        *({"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": n, "input": i} for n, i in calls)], **kw)


class FakeAnthropic:
    """Records every request; answers with the scripted replies, in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **body):
        self.requests.append(body)
        if not self.replies:
            raise AssertionError("the fake client ran out of scripted replies")
        reply = self.replies.pop(0)
        return reply(body) if callable(reply) else reply


class FakeLedger:
    def __init__(self, spent: float = 0.0):
        self._spent = spent
        self.rows: list[dict] = []

    def spent(self) -> float:
        return self._spent + sum(r["cost_usd"] for r in self.rows)

    def record(self, attempts, *, purpose, run_id, request_id):
        self.rows += [dict(model=a.model, cost_usd=a.cost_usd, purpose=purpose, run_id=run_id,
                           input_tokens=a.input_tokens, output_tokens=a.output_tokens) for a in attempts]


def word_embed(texts: list[str], dims: int = 64) -> list[list[float]]:
    """A free stand-in for the real embedding: hashed words, so shared words mean similar vectors."""
    out = []
    for t in texts:
        v = [0.0] * dims
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dims] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out
