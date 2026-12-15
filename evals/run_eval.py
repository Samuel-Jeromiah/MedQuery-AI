"""Part 4: run the 20 gold questions through each setup, and score every answer.

    python evals/run_eval.py --models haiku --modes ladder one_pass agent     # cheapest first
    python evals/run_eval.py --models sonnet opus --modes one_pass agent
    python evals/run_eval.py --models haiku --modes agent --limit 2           # a quick check

Setups:
- agent     the full agent: templates first, then the supervisor with its 12 tools
- one_pass  one call to the SQL writer (schema, rules, the 5 closest examples), run once
- ladder    a ladder of improvements, one model: schema only, then + rules, then + 5 fixed
            examples, then + retries. (+ the 5 closest examples is one_pass, and the last
            step, the full agent, is agent.)

An answer is right when its rows match the gold rows (evals/scoring.py). Each answer is one
line in evals/results/<run>.jsonl; evals/report.py builds the tables. Every Claude call is
priced in the ledger (purpose "eval"), and the run stops itself past --cap dollars.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from agent import memory, router, telemetry  # noqa: E402
from agent.claude import MODELS, BudgetExceeded, Claude, Ledger  # noqa: E402
from agent.examples import EXAMPLES  # noqa: E402
from agent.graph import AgentDeps, ask, build_graph  # noqa: E402
from agent.tools import write_sql  # noqa: E402
from evals.gold_set import GOLD_SET  # noqa: E402
from evals.scoring import score  # noqa: E402
from safe_sql import safe_execute  # noqa: E402

RESULTS = ROOT / "evals" / "results"
MAX_RUNS = 3
# The ladder's fixed examples: the same 5 for every question, chosen to cover different patterns.
FIXED_QUESTIONS = (
    "List the 10 newest reviews mainly about breast cancer.",
    "How many articles mention pembrolizumab each year since 2015?",
    "What were the 10 most used author keywords in 2022 articles?",
    "How many articles appeared in Frontiers in Immunology?",
    "Compare how many articles have an author from China, from the USA and from Japan.",
)
FIXED = [{"question": e.question, "sql": e.sql} for e in EXAMPLES if e.question in FIXED_QUESTIONS]
LADDER = (("schema_only", dict(rules=False, examples="none", retries=False)),
          ("rules", dict(rules=True, examples="none", retries=False)),
          ("fixed_examples", dict(rules=True, examples="fixed", retries=False)),
          ("retries", dict(rules=True, examples="retrieved", retries=True)))
ONE_PASS = dict(rules=True, examples="retrieved", retries=False)


def gold_answers() -> dict[str, dict]:
    out = {}
    for g in GOLD_SET:
        res = safe_execute(g.sql, max_rows=200)
        if not res.ok:
            raise SystemExit(f"gold SQL for {g.id} failed: {res.error}")
        out[g.id] = {"columns": list(res.df.columns), "rows": res.df.values.tolist()}
    return out


def sql_writer(claude: Claude, store, question: str, *, rules: bool, examples: str, retries: bool) -> dict:
    """One-pass and the ladder: write SQL, run it; with retries (the failed SQL and the database's
    error go back to the writer), up to 3 runs."""
    shown = (None if examples == "none" else FIXED if examples == "fixed"
             else memory.find_examples(store, question, k=5))
    out = write_sql(claude, question, examples=shown, rules=rules)
    sql, res, runs = None, None, 0
    while "sql" in out:
        sql, runs = out["sql"], runs + 1
        res = safe_execute(sql)
        if res.ok or not retries or runs >= MAX_RUNS:
            break
        out = write_sql(claude, question, rules=rules, failed_sql=sql, error=res.error)
    ok = res is not None and res.ok
    return {"sql": sql, "sql_tries": runs,
            "result": {"columns": list(res.df.columns), "rows": res.df.values.tolist()} if ok else None,
            "error": None if ok else (res.error if res is not None else out.get("error"))}


def agent_turn(graph, claude: Claude, store, run_id: str, qid: str, question: str) -> dict:
    thread, user = f"{run_id}-{qid}", f"eval-{run_id}-{qid}"
    deps = AgentDeps(claude=claude, store=store, telemetry=telemetry.record)
    try:
        out = ask(graph, deps, thread_id=thread, user_id=user, question=question)
        clarified = out.status == "waiting"
        if clarified:
            out = ask(graph, deps, thread_id=thread, user_id=user, clarification="Use your best judgment.")
    finally:
        memory.get_checkpointer().delete_thread(thread)
        memory.forget_user(store, user)
    picked = next((s for s in out.trace if s["step"] == "router"), {})
    runs = sum(1 for s in out.trace if s["step"] == "tools" for c in s["calls"] if c["tool"] == "execute_sql")
    return {"sql": out.sql, "result": out.result, "route": out.route, "template_used": picked.get("picked"),
            "router": router.ROUTER_VERSION, "fell_back_from_template": any(s["step"] == "template_mismatch" for s in out.trace),
            "sql_tries": runs, "clarified": clarified, "answer": out.answer[:600],
            "error": None if out.result else "no successful query"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=["haiku"])
    ap.add_argument("--modes", nargs="+", choices=["ladder", "one_pass", "agent"], default=["agent"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N gold questions")
    ap.add_argument("--only", nargs="+", default=None, help="only these gold questions, such as G03 G08")
    ap.add_argument("--cap", type=float, default=2.0, help="stop when this run has spent this many dollars")
    args = ap.parse_args()

    questions = GOLD_SET[: args.limit] if args.limit else GOLD_SET
    if args.only:
        questions = [g for g in questions if g.id in set(args.only)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    # Unique even when two runs start in the same second: agent turns use it for their
    # conversation and user ids, which must never be shared between runs.
    run_id = f"eval-{stamp}-{'-'.join(args.models)}-{uuid.uuid4().hex[:6]}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{stamp}-{'-'.join(args.models)}{'-limit' if args.limit else ''}{'-only' if args.only else ''}.jsonl"
    store, graph = memory.get_store(), build_graph(memory.get_checkpointer())
    gold = gold_answers()
    spent_before = Ledger().spent()
    print(f"run {run_id}: {len(questions)} questions, models {args.models}, modes {args.modes} -> {path.name}")

    with path.open("a", encoding="utf-8") as f:
        for name in args.models:
            claude = Claude(main=MODELS[name], purpose="eval", run_id=f"{run_id}-{name}")
            jobs = []
            if "ladder" in args.modes:
                jobs += [("ladder", step, cfg) for step, cfg in LADDER]
            if "one_pass" in args.modes:
                jobs.append(("one_pass", None, ONE_PASS))
            if "agent" in args.modes:
                jobs.append(("agent", None, None))
            for mode, step, cfg in jobs:
                for g in questions:
                    calls, spent, t0 = claude.calls, claude.spent, time.time()
                    try:
                        if mode == "agent":
                            out = agent_turn(graph, claude, store, run_id, g.id, g.question)
                        else:
                            out = sql_writer(claude, store, g.question, **cfg)
                    except BudgetExceeded as e:
                        print(f"[STOP] {e}")
                        return 1
                    except Exception as e:   # record it and go on: one bad answer shouldn't stop the run
                        out = {"sql": None, "result": None, "error": f"{type(e).__name__}: {e}"}
                    right, reason = score(gold[g.id], out.get("result"))
                    row = {"run": run_id, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "model": name, "mode": mode, "step": step, "qid": g.id, "difficulty": g.difficulty,
                           "question": g.question, "right": right, "reason": reason,
                           "template_expected": g.template, "llm_calls": claude.calls - calls,
                           "cost_usd": round(claude.spent - spent, 6), "seconds": round(time.time() - t0, 2),
                           **{k: v for k, v in out.items() if k != "result"},
                           "rows": (out.get("result") or {}).get("rows", [])[:10]}
                    f.write(json.dumps(row, default=str) + "\n")
                    f.flush()
                    print(f"{name:6} {mode:8} {step or '':14} {g.id} {'RIGHT' if right else 'wrong':5} "
                          f"${row['cost_usd']:.4f} {row['seconds']:5.1f}s  {reason}", flush=True)
                    if Ledger().spent() - spent_before > args.cap:
                        print(f"[STOP] this run passed its ${args.cap:.2f} cap")
                        return 1
    print(f"done: this run cost ${Ledger().spent() - spent_before:.4f}; total Claude spend ${Ledger().spent():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
