"""The Phase 4 pilot: 3 questions through the whole agent on each model (about $0.20 in all).

    python scripts/pilot.py               # haiku, sonnet, then opus
    python scripts/pilot.py haiku         # just one

P1 should be answered by a template, P2 needs the agent, and P3 is a follow-up to P2 in the same
conversation. Each answer's rows are compared with the correct rows, worked out by SQL written by
hand. Every Claude call is priced in the ledger (purpose "pilot"), every question gets a telemetry
row, and the script stops itself past $0.60. None of the questions is in the gold set.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import memory, telemetry  # noqa: E402
from agent.claude import MODELS, Claude, Ledger  # noqa: E402
from agent.graph import AgentDeps, ask, build_graph  # noqa: E402
from safe_sql import safe_execute  # noqa: E402

CAP_USD = 0.60
_MICROBIOME = """FROM articles a JOIN journals j ON j.id = a.journal_id
JOIN article_mesh am ON am.article_id = a.pmid AND am.is_major JOIN mesh_terms mt ON mt.id = am.mesh_id
WHERE mt.term = 'Gastrointestinal Microbiome' AND a.year >= 2018"""
QUESTIONS = (
    ("P1", "How many articles mention atezolizumab since 2020?",
     "SELECT COUNT(*) FROM articles WHERE (title ILIKE '%atezolizumab%' OR abstract ILIKE '%atezolizumab%') AND year >= 2020"),
    ("P2", "Which 4 journals published the most articles mainly about the gut microbiome since 2018?",
     f"SELECT j.name, COUNT(*) AS n {_MICROBIOME} GROUP BY j.name ORDER BY n DESC, j.name LIMIT 4"),
    ("P3", "Now show the same ranking, but only for reviews.",
     f"SELECT j.name, COUNT(*) AS n {_MICROBIOME} AND a.kind = 'review' GROUP BY j.name ORDER BY n DESC, j.name LIMIT 4"),
)


def as_set(rows) -> set:
    return {tuple(sorted(map(str, r))) for r in rows}


def pilot(name: str, expected: dict, spent_before: float) -> list[dict]:
    stamp = int(time.time())
    claude = Claude(main=MODELS[name], purpose="pilot", run_id=f"pilot-{name}-{stamp}")
    deps = AgentDeps(claude=claude, store=memory.get_store(), telemetry=telemetry.record)
    graph = build_graph(memory.get_checkpointer())
    print(f"\n== {name} ({MODELS[name]})")
    out_rows = []
    for qid, question, _ in QUESTIONS:
        thread = f"pilot-{name}-{stamp}-" + ("a" if qid == "P1" else "b")   # P2 and P3 share a conversation
        out = ask(graph, deps, thread_id=thread, user_id="pilot", question=question)
        if out.status == "waiting":
            print(f"  {qid} asked: {out.clarifying_question['question']} -> answering 'use your best judgment'")
            out = ask(graph, deps, thread_id=thread, user_id="pilot", clarification="Use your best judgment.")
        right = out.result is not None and as_set(out.result["rows"]) == as_set(expected[qid])
        steps = " > ".join(s["step"] + (f"({','.join(s['tools'])})" if s.get("tools") else "") for s in out.trace)
        print(f"  {qid} [{out.route}] {'RIGHT' if right else 'CHECK'}  {out.llm_calls} calls  ${out.cost_usd:.4f}  {out.seconds}s")
        print(f"     answer: {out.answer}")
        print(f"     steps:  {steps}")
        print(f"     SQL:    {' '.join((out.sql or '-').split())[:220]}")
        out_rows.append({"model": name, "q": qid, "route": out.route, "right": right, "cost": out.cost_usd,
                         "calls": out.llm_calls, "seconds": out.seconds})
        if Ledger().spent() - spent_before > CAP_USD:
            raise SystemExit(f"[STOP] the pilot passed its ${CAP_USD:.2f} cap")
    return out_rows


def main() -> int:
    names = sys.argv[1:] or ["haiku", "sonnet", "opus"]
    expected = {qid: safe_execute(sql).df.values.tolist() for qid, _, sql in QUESTIONS}
    before = Ledger().spent()
    rows = []
    try:
        for name in names:
            rows += pilot(name, expected, before)
    finally:
        memory.forget_user(memory.get_store(), "pilot")
    print("\n== summary")
    for name in names:
        mine = [r for r in rows if r["model"] == name]
        print(f"  {name:6} right {sum(r['right'] for r in mine)}/{len(mine)}  routes "
              f"{'/'.join(r['route'] for r in mine)}  ${sum(r['cost'] for r in mine):.4f}  "
              f"{sum(r['seconds'] for r in mine):.1f}s")
    print(f"\nThe pilot cost ${Ledger().spent() - before:.4f}. Total Claude spend so far: ${Ledger().spent():.4f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
