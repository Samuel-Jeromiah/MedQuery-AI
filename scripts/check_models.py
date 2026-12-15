"""One small live check per model: Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 (about $0.10 in all).

    python scripts/check_models.py              # all three, cheapest first
    python scripts/check_models.py haiku        # just one

For each model it:
1. writes SQL for two questions with the SQL writer and runs it. The first call writes the
   cached instructions; the second should read them (cache read > 0);
2. sends all 12 tool definitions with a question and answers the tool calls for real, sending
   the thinking blocks back. This proves the API accepts the strict schemas and our replay.
Every call is priced in agent.spend_ledger with purpose "phase3-check". The script stops itself
if its own spend passes $0.30. None of the questions is in the gold set.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import memory, tools  # noqa: E402
from agent.claude import MODELS, Claude, Ledger  # noqa: E402
from safe_sql import safe_execute  # noqa: E402

SCRIPT_CAP_USD = 0.30
SQL_QUESTIONS = (
    "How many articles mainly about glioblastoma were published from 2018 to 2022?",
    "Which 3 journals published the most reviews mainly about NK cells?",
)
TOOL_QUESTION = "How many articles mention durvalumab?"
TOOL_SYSTEM = ("You answer questions about a PubMed database of cancer immunotherapy articles, using the "
               "tools. Get SQL from generate_sql, run it with execute_sql, then answer in one sentence.")
spent = 0.0


def show(label: str, reply) -> None:
    global spent
    spent += reply.cost_usd
    a = reply.attempts[-1]
    print(f"    {label:24} in {a.input_tokens:>5}  cache write {a.cache_write_tokens:>5}  cache read "
          f"{a.cache_read_tokens:>5}  out {a.output_tokens:>4}  ${reply.cost_usd:.4f}"
          + ("  (fell back)" if reply.fell_back else "") + ("  REFUSED" if reply.refused else ""))
    if spent > SCRIPT_CAP_USD:
        raise SystemExit(f"[STOP] this check has spent ${spent:.3f}, over its ${SCRIPT_CAP_USD:.2f} cap")


class Spy:
    """Wraps Claude.ask to print every call, including the ones the tools make."""

    def __init__(self, claude: Claude):
        self.claude, self.n = claude, 0

    def __getattr__(self, name):
        return getattr(self.claude, name)

    def ask(self, **kw):
        reply = self.claude.ask(**kw)
        self.n += 1
        show(f"call {self.n} ({kw.get('role', 'main')})", reply)
        return reply


def check(name: str) -> None:
    model = MODELS[name]
    print(f"\n== {name} ({model})")
    claude = Spy(Claude(main=model, purpose="phase3-check", run_id=f"check-{name}-{int(time.time())}"))
    store = memory.get_store()

    print("  1. SQL writer, twice (the second should read the cache)")
    for q in SQL_QUESTIONS:
        out = tools.write_sql(claude, q, examples=memory.find_examples(store, q, k=5))
        if "sql" not in out:
            print("    ", out)
            continue
        res = safe_execute(out["sql"], max_rows=5)
        answer = res.df.head(3).to_dict(orient="records") if res.ok else res.error
        print(f"    Q: {q}\n    SQL: {' '.join(out['sql'].split())}\n    assumed: {out['assumptions'] or '-'}"
              f"\n    answer: {answer}")

    print("  2. All 12 tools, with the tool calls answered for real")
    ctx = tools.ToolContext(claude=claude, store=store, user_id="phase3-check")
    messages = [{"role": "user", "content": TOOL_QUESTION}]
    for _ in range(4):
        reply = claude.ask(role="main", system=TOOL_SYSTEM, messages=messages, tools=tools.definitions(),
                           cache_conversation=True)
        messages.append({"role": "assistant", "content": reply.content})
        if not reply.tool_calls:
            print(f"    final answer: {reply.text.strip()}")
            break
        results = []
        for call in reply.tool_calls:
            content, is_error = tools.run_tool(ctx, call["name"], call["input"])
            print(f"    tool {call['name']}({', '.join(f'{k}={v!r}' for k, v in call['input'].items() if v)[:110]})")
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})


def main() -> int:
    names = sys.argv[1:] or ["haiku", "sonnet", "opus"]
    before = Ledger().spent()
    for name in names:
        check(name)
    print(f"\nThis check cost ${spent:.4f}. Total Claude spend so far: ${Ledger().spent():.4f} "
          f"(was ${before:.4f}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
