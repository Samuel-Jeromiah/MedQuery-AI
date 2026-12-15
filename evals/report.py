"""Part 4: the results tables, from evals/results/*.jsonl.

    python evals/report.py        # prints the tables and writes evals/results/summary.md

For each setup the latest answer to each gold question counts, so a re-run replaces older
answers. Trial runs (files ending in -limit.jsonl) are left out.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from evals.gold_set import GOLD_SET  # noqa: E402
from evals.practice import SHAPE_TRAPS  # noqa: E402

TRAP_QUESTIONS = {q for _, q in SHAPE_TRAPS}

RESULTS = ROOT / "evals" / "results"
MODEL_NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5"}
LADDER = (("schema_only", "ladder", "schema_only", "the schema only"),
          ("rules", "ladder", "rules", "+ the PubMed rules and glossary"),
          ("fixed_examples", "ladder", "fixed_examples", "+ the same 5 examples for every question"),
          ("retrieved_examples", "one_pass", None, "+ the 5 closest examples instead (one-pass)"),
          ("retries", "ladder", "retries", "+ retries: failed SQL and its error go back, up to 3 runs"),
          ("agent", "agent", None, "the full agent: templates, supervisor, 12 tools"))


def load() -> tuple[dict[tuple, dict], dict[tuple, dict]]:
    """The latest answer per setup and question, for the current router, and separately for
    agent runs made with the first router (rows without a "router" field)."""
    latest: dict[tuple, dict] = {}
    first_router: dict[tuple, dict] = {}
    for path in sorted(RESULTS.glob("*.jsonl")):
        if path.stem.endswith("-limit"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["model"], row["mode"], row["step"], row["qid"])
            target = first_router if row["mode"] == "agent" and row.get("router", 1) == 1 else latest
            if key not in target or row["at"] >= target[key]["at"]:
                target[key] = row
    return latest, first_router


def router_dev() -> dict[int, tuple[int, int, int, int]]:
    """Practice-question scores of the template check, per router version (the latest run)."""
    out: dict[int, tuple] = {}
    for path in sorted(RESULTS.glob("router-dev-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["rows"]
        practice = [r for r in rows if r["question"] not in TRAP_QUESTIONS]
        traps = [r for r in rows if r["question"] in TRAP_QUESTIONS]
        out[data["router"]] = (sum(r["right"] for r in practice), len(practice),
                               sum(r["right"] for r in traps), len(traps))
    return out


def setup_rows(latest, model, mode, step=None) -> list[dict]:
    return [latest[k] for k in sorted(latest) if k[0] == model and k[1] == mode and k[2] == step]


# ------------------------------------------------------------------------- the numbers --
# Each function returns plain numbers. main() prints them as summary.md, and the app's
# Results page draws them, so the two can't disagree.
MODELS = ("haiku", "sonnet", "opus")
MODES = (("one_pass", "one-pass"), ("agent", "agent"))
LEVELS = ("easy", "medium", "hard")


def _summary(model: str, mode: str, rows: list[dict]) -> dict:
    by_level = {level: [0, 0] for level in LEVELS}
    for r in rows:
        by_level.setdefault(r["difficulty"], [0, 0])
        by_level[r["difficulty"]][0] += r["right"]
        by_level[r["difficulty"]][1] += 1
    return {"model": model, "mode": mode, "model_name": MODEL_NAMES[model], "mode_name": dict(MODES)[mode],
            "right": sum(r["right"] for r in rows), "n": len(rows),
            "by_level": {level: tuple(by_level[level]) for level in LEVELS},
            "cost": statistics.mean(r["cost_usd"] for r in rows),
            "seconds": statistics.median(r["seconds"] for r in rows),
            "calls": statistics.mean(r["llm_calls"] for r in rows)}


def setups(latest, n: int) -> list[dict]:
    """One row per model and setup that answered all n gold questions: right answers in all and per
    level, mean cost per question, median time and mean Claude calls."""
    return [_summary(model, mode, rows) for model in MODELS for mode, _ in MODES
            if len(rows := setup_rows(latest, model, mode)) >= n]


def first_router_setups(first_router, n: int) -> list[dict]:
    """The same summary for the agent runs made with the first template router."""
    return [_summary(model, "agent", rows) for model in MODELS
            if len(rows := setup_rows(first_router, model, "agent")) == n]


def ladder(latest, n: int) -> list[dict]:
    """The ladder on Haiku: what the SQL writer gets at each step, right answers, and cost for all n."""
    return [{"what": what, "right": sum(r["right"] for r in rows), "n": n, "cost": sum(r["cost_usd"] for r in rows)}
            for _, mode, step, what in LADDER if len(rows := setup_rows(latest, "haiku", mode, step)) == n]


def routes(latest, n: int) -> list[dict]:
    """How each model's agent answered: by a template or by writing SQL, and how often it clarified."""
    out = []
    for model in MODELS:
        rows = setup_rows(latest, model, "agent")
        if len(rows) < n:
            continue
        expected = [r for r in rows if r["template_expected"]]
        agent_rows = [r for r in rows if r.get("route") != "template"]
        out.append({"model": model, "model_name": MODEL_NAMES[model],
                    "template": sum(1 for r in rows if r.get("route") == "template"),
                    "expected_used": sum(1 for r in expected if r.get("template_used") == r["template_expected"]),
                    "expected": len(expected),
                    "unexpected": sum(1 for r in rows if r.get("template_used") and not r["template_expected"]),
                    "sql_runs": statistics.mean(r.get("sql_tries", 0) for r in agent_rows) if agent_rows else None,
                    "clarified": sum(1 for r in rows if r.get("clarified"))})
    return out


def grid(latest, n: int) -> tuple[list[tuple[str, str, str]], list[dict]]:
    """Question by question: the complete setups as (short label, model, mode), and per gold question
    whether each setup got it right."""
    complete = [(f"{m[:1].upper()}-{'agent' if mode == 'agent' else '1pass'}", m, mode)
                for m in MODELS for mode, _ in MODES if len(setup_rows(latest, m, mode)) == n]
    rows = [{"id": g.id, "level": g.difficulty, "question": g.question,
             "right": [bool((r := latest.get((m, mode, None, g.id))) and r["right"]) for _, m, mode in complete]}
            for g in GOLD_SET]
    return complete, rows


def answers_cost(latest) -> float:
    """What the counted answers cost, from the runs' own measurements."""
    return sum(r["cost_usd"] for r in latest.values())


# ------------------------------------------------------------------------ summary.md --
def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _setup_cells(s: dict) -> list[str]:
    return [f"${s['cost']:.4f}", f"{s['seconds']:.1f}s", f"{s['calls']:.1f}"]


def render(latest, first_router, dev) -> str:
    n = len(GOLD_SET)
    out = ["# MedQuery-AI evaluation: 20 gold questions", ""]

    # 1. models x setups
    comp = [[f"{s['model_name']}, {s['mode_name']}", f"**{s['right']}/{n}**",
             *(f"{s['by_level'][level][0]}/{s['by_level'][level][1]}" for level in LEVELS), *_setup_cells(s)]
            for s in setups(latest, n)]
    comp += [[f"{s['model_name']}, agent, first run (router v1)", f"{s['right']}/{n}", "", "", "", *_setup_cells(s)]
             for s in first_router_setups(first_router, n)]
    out += ["## Models and setups", "",
            table(["Setup", "Right", "Easy", "Medium", "Hard", "Cost per question", "Median time",
                   "Claude calls"], comp), ""]

    # 2. the ladder
    steps = [[s["what"], f"{s['right']}/{s['n']}", f"${s['cost']:.3f}"] for s in ladder(latest, n)]
    if steps:
        out += ["## The ladder, on Haiku 5.5", "", "Each step adds one thing to the step before it.", "",
                table(["The SQL writer gets", "Right", "Cost for 20"], steps), ""]

    # 2b. the router fix, measured on practice questions only
    if dev:
        out += ["## The template check, before and after the fix", "",
                "Measured on practice questions only, never the gold set: "
                "[evals/practice.py](../practice.py).", "",
                table(["Router", "Practice questions", "Shape traps"],
                      [[f"v{v}", f"{a}/{b}", f"{c}/{d}"] for v, (a, b, c, d) in sorted(dev.items())]), ""]

    # 3. how the agent answered
    answered = [[r["model_name"], r["template"], f"{r['expected_used']}/{r['expected']}", r["unexpected"],
                 f"{r['sql_runs']:.1f}" if r["sql_runs"] is not None else "-", r["clarified"]]
                for r in routes(latest, n)]
    if answered:
        out += ["## How the agent answered", "",
                table(["Model", "Answered by a template", "Expected template used",
                       "Template used where none was expected", "SQL runs per agent question",
                       "Clarifying questions"], answered), ""]

    # 4. question by question
    complete, questions = grid(latest, n)
    rows = [[q["id"], q["level"], q["question"][:70] + ("…" if len(q["question"]) > 70 else ""),
             *("✓" if right else "✗" for right in q["right"])] for q in questions]
    out += ["## Question by question", "",
            table(["Q", "Level", "Question", *(label for label, _, _ in complete)], rows), ""]

    # 5. what it cost
    out += [f"The answers above cost **${answers_cost(latest):.2f}** in Claude calls (from the runs' own "
            "measurements; the database ledger has the full history).", ""]
    return "\n".join(out)


def main() -> int:
    latest, first_router = load()
    if not latest:
        print("No results yet: run evals/run_eval.py first.")
        return 1
    text = render(latest, first_router, router_dev())
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
