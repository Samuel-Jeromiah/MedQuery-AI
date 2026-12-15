"""The one way the agent talks to Claude: model choice, caching, refusals and the spend ledger.

Every call goes through Claude.ask(), which
- picks the model for the role: "main" is the model under test (MEDQUERY_MAIN_MODEL: opus,
  sonnet or haiku) and "small" is always Claude Haiku 5.5 (table choice, explanations,
  template fitting);
- sets effort explicitly (MEDQUERY_EFFORT, default low): thinking can't be turned off on
  Opus 5.5, so effort is what keeps it short. Haiku's small steps run with thinking off;
- marks the stable part of the prompt for caching, so repeats read it at 5-10% of the price;
- opts Opus and Sonnet into server-side fallbacks (Haiku 5.5 has none), and returns a
  refusal as a normal reply instead of crashing;
- refuses to start a call that could push total spend past CLAUDE_BUDGET_USD, and
- writes one row per attempt into agent.spend_ledger, priced from the response's own usage.

Prices are USD per million tokens, from the Claude API docs (December 2026).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

MODELS = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}
SMALL_MODEL = MODELS["haiku"]
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CACHE = {"type": "ephemeral"}            # 5-minute cache
CACHE_WRITE_5M, CACHE_WRITE_1H = 1.25, 2.0


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    long_input: float | None = None      # Haiku 5.5 charges more when a prompt is over 100K tokens
    long_output: float | None = None


PRICES = {
    "claude-opus-5-5": Price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, long_input=0.50, long_output=2.50),
    # models a server-side fallback can hand a request to
    "claude-opus-5": Price(5.00, 25.00, 0.50),
    "claude-opus-4-8": Price(5.00, 25.00, 0.50),
}
UNLISTED = Price(10.00, 50.00, 1.00)     # priced high on purpose, so the budget errs on the safe side
LONG_PROMPT = 100_000


class BudgetExceeded(RuntimeError):
    """The call could take total Claude spend past CLAUDE_BUDGET_USD, so it was not made."""


def budget_usd() -> float:
    return float(os.getenv("CLAUDE_BUDGET_USD", "5"))


def main_model() -> str:
    name = os.getenv("MEDQUERY_MAIN_MODEL", "opus").strip().lower()
    if name not in MODELS:
        raise ValueError(f"MEDQUERY_MAIN_MODEL must be one of {', '.join(MODELS)}")
    return MODELS[name]


def cost_usd(model: str, *, input_tokens: int = 0, cache_write_5m: int = 0, cache_write_1h: int = 0,
             cache_read: int = 0, output_tokens: int = 0) -> float:
    """What one attempt cost, from its token counts."""
    p = PRICES.get(model, UNLISTED)
    prompt = input_tokens + cache_write_5m + cache_write_1h + cache_read
    if p.long_input and prompt > LONG_PROMPT:
        inp, out, read = p.long_input, p.long_output, p.long_input * 0.1
    else:
        inp, out, read = p.input, p.output, p.cache_read
    return (input_tokens * inp + cache_write_5m * inp * CACHE_WRITE_5M + cache_write_1h * inp * CACHE_WRITE_1H
            + cache_read * read + output_tokens * out) / 1_000_000


@dataclass
class Attempt:
    """Token counts and cost of one model attempt (a fallback adds a second attempt)."""
    model: str
    input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    cost_usd: float


def attempts_from(usage: Any, model: str) -> list[Attempt]:
    """One Attempt per model that ran. usage.iterations is the per-attempt record when present."""
    entries = list(getattr(usage, "iterations", None) or []) or [usage]
    out = []
    for e in entries:
        breakdown = getattr(e, "cache_creation", None)
        write_1h = getattr(breakdown, "ephemeral_1h_input_tokens", 0) or 0
        write_all = getattr(e, "cache_creation_input_tokens", 0) or 0
        tokens = dict(input_tokens=e.input_tokens or 0, cache_read=getattr(e, "cache_read_input_tokens", 0) or 0,
                      output_tokens=e.output_tokens or 0)
        attempt_model = getattr(e, "model", None) or model
        cost = cost_usd(attempt_model, cache_write_5m=write_all - write_1h, cache_write_1h=write_1h, **tokens)
        out.append(Attempt(attempt_model, tokens["input_tokens"], write_all, tokens["cache_read"],
                           tokens["output_tokens"], cost))
    return out


class Ledger:
    """agent.spend_ledger: one row per attempt. The budget stop sums cost_usd."""

    def __init__(self, engine=None):
        if engine is None:
            from db import get_engine
            engine = get_engine()
        self.engine = engine

    def spent(self) -> float:
        from sqlalchemy import text
        with self.engine.connect() as c:
            return float(c.execute(text("SELECT COALESCE(SUM(cost_usd), 0) FROM agent.spend_ledger")).scalar())

    def by_purpose(self) -> dict[str, float]:
        """Total spend per purpose (eval, app, pilot, ...), largest first."""
        from sqlalchemy import text
        with self.engine.connect() as c:
            rows = c.execute(text("SELECT purpose, SUM(cost_usd) FROM agent.spend_ledger "
                                  "GROUP BY purpose ORDER BY 2 DESC, 1")).all()
        return {purpose: float(total) for purpose, total in rows}

    def record(self, attempts: list[Attempt], *, purpose: str, run_id: str | None, request_id: str | None) -> None:
        from sqlalchemy import text
        rows = [dict(run_id=run_id, purpose=purpose, model=a.model, input_tokens=a.input_tokens,
                     cache_write_tokens=a.cache_write_tokens, cache_read_tokens=a.cache_read_tokens,
                     output_tokens=a.output_tokens, cost_usd=round(a.cost_usd, 6), request_id=request_id)
                for a in attempts]
        with self.engine.begin() as c:
            c.execute(text("""INSERT INTO agent.spend_ledger
                (run_id, purpose, model, input_tokens, cache_write_tokens, cache_read_tokens,
                 output_tokens, cost_usd, request_id)
                VALUES (:run_id, :purpose, :model, :input_tokens, :cache_write_tokens, :cache_read_tokens,
                        :output_tokens, :cost_usd, :request_id)"""), rows)


@dataclass
class Reply:
    model: str                                   # the model that produced the reply
    content: list[dict]                          # every block, as dicts: append them unchanged to replay
    text: str
    tool_calls: list[dict]
    stop_reason: str
    attempts: list[Attempt]
    data: Any = None                             # the parsed JSON when a schema was given
    refusal_category: str | None = None
    fell_back: bool = False

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


@dataclass
class Claude:
    """Claude for the agent: Claude(purpose="eval", run_id="...").ask(...)."""
    client: Any = None
    ledger: Any = None
    main: str = field(default_factory=main_model)
    effort: str = field(default_factory=lambda: os.getenv("MEDQUERY_EFFORT", "low"))
    purpose: str = "app"
    run_id: str | None = None
    # running totals for this object, so a caller can measure one question
    calls: int = field(default=0, init=False)
    spent: float = field(default=0.0, init=False)
    tokens_in: int = field(default=0, init=False)
    tokens_out: int = field(default=0, init=False)

    def __post_init__(self):
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic(timeout=90.0, max_retries=2)
        if self.ledger is None:
            self.ledger = Ledger()

    def model_for(self, role: str) -> str:
        if role not in ("main", "small"):
            raise ValueError("role must be 'main' or 'small'")
        return self.main if role == "main" else SMALL_MODEL

    def request(self, *, role: str, system: str | list[dict], messages: list[dict], tools: list[dict] | None = None,
                schema: dict | None = None, max_tokens: int | None = None, cache_conversation: bool = False) -> dict:
        """The request body, without sending it (tests read it)."""
        model = self.model_for(role)
        if isinstance(system, str):
            system = [{"type": "text", "text": system, "cache_control": CACHE}]
        output_config: dict[str, Any] = {"effort": self.effort if role == "main" else "low"}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        body: dict[str, Any] = dict(model=model, system=system, messages=messages, output_config=output_config,
                                    max_tokens=max_tokens or (8000 if role == "main" else 1500))
        if tools:
            body["tools"] = tools
        if cache_conversation:
            body["cache_control"] = CACHE           # also caches the growing conversation, for tool loops
        if role == "small":
            body["thinking"] = {"type": "disabled"}  # allowed on Haiku 5.5 at effort high or below
        if model != SMALL_MODEL:
            body["betas"] = [FALLBACK_BETA]
            body["fallbacks"] = "default"            # Haiku 5.5 has no server-side fallback
        return body

    def ask(self, *, role: str = "main", system: str | list[dict], messages: list[dict],
            tools: list[dict] | None = None, schema: dict | None = None, max_tokens: int | None = None,
            cache_conversation: bool = False, purpose: str | None = None) -> Reply:
        body = self.request(role=role, system=system, messages=messages, tools=tools, schema=schema,
                            max_tokens=max_tokens, cache_conversation=cache_conversation)
        worst = worst_case_cost(body)
        spent = self.ledger.spent()
        if spent + worst > budget_usd():
            raise BudgetExceeded(f"Claude budget: ${spent:.2f} of ${budget_usd():.2f} spent, and this call "
                                 f"could cost up to ${worst:.2f}.")
        send = self.client.beta.messages.create if "betas" in body else self.client.messages.create
        resp = send(**body)
        attempts = attempts_from(resp.usage, resp.model)
        self.ledger.record(attempts, purpose=purpose or self.purpose, run_id=self.run_id,
                           request_id=getattr(resp, "_request_id", None))
        self.calls += 1
        self.spent += sum(a.cost_usd for a in attempts)
        self.tokens_in += sum(a.input_tokens + a.cache_write_tokens + a.cache_read_tokens for a in attempts)
        self.tokens_out += sum(a.output_tokens for a in attempts)
        return _reply(resp, attempts, schema is not None)


def worst_case_cost(body: dict) -> float:
    """An upper bound for a request: every prompt token as a cache write, and max_tokens of output.
    About 3 characters per token over-counts, which is the safe direction."""
    prompt = {k: body.get(k) for k in ("system", "messages", "tools")}
    tokens_in = len(json.dumps(prompt, default=str)) // 3 + 50
    p = PRICES.get(body["model"], UNLISTED)
    return (tokens_in * p.input * CACHE_WRITE_5M + body["max_tokens"] * p.output) / 1_000_000


def _reply(resp: Any, attempts: list[Attempt], wants_json: bool) -> Reply:
    blocks = [b.model_dump(mode="json", by_alias=True, exclude_none=True) for b in resp.content]
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    details = getattr(resp, "stop_details", None)
    reply = Reply(
        model=resp.model, content=blocks, text=text, stop_reason=resp.stop_reason or "",
        tool_calls=[b for b in blocks if b.get("type") == "tool_use"], attempts=attempts,
        refusal_category=getattr(details, "category", None) if resp.stop_reason == "refusal" else None,
        fell_back=any(getattr(e, "type", "") == "fallback_message"
                      for e in (getattr(resp.usage, "iterations", None) or [])),
    )
    if wants_json and not reply.refused and not reply.truncated:
        reply.data = json.loads(text)
    return reply
