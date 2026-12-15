"""Check the template router on practice questions, never the gold set. About $0.01 a run.

    python evals/router_dev.py

For each practice question: the shortlist by meaning, then Haiku's fit check, as the agent
does it. A choice is right when it is the expected template, or none when none should fit.
Results go to evals/results/router-dev-<stamp>.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from agent import memory, router  # noqa: E402
from agent.claude import Claude  # noqa: E402
from agent.templates import BY_ID  # noqa: E402
from evals.practice import PRACTICE, SHAPE_TRAPS  # noqa: E402


def main() -> int:
    store = memory.get_store()
    claude = Claude(purpose="router-dev", run_id="router-dev")
    rows = []
    for expected, question in [*PRACTICE, *SHAPE_TRAPS]:
        shortlist = [BY_ID[h["template"]] for h in memory.find_templates(store, question, k=3)]
        fit = router.fit_template(claude, question, shortlist, profile={}, previous_question=None)
        chosen = fit["template"].id if fit["template"] else None
        rows.append({"question": question, "expected": expected, "chosen": chosen, "right": chosen == expected,
                     "shortlist": [t.id for t in shortlist], "reason": fit["reason"]})
        print(f"{'RIGHT' if chosen == expected else 'wrong':5} expected {expected or 'none':18} chose "
              f"{chosen or 'none':18} {question}")
    practice_right = sum(r["right"] for r in rows[:len(PRACTICE)])
    traps_right = sum(r["right"] for r in rows[len(PRACTICE):])
    print(f"\nrouter v{router.ROUTER_VERSION}: practice {practice_right}/{len(PRACTICE)}, "
          f"shape traps {traps_right}/{len(SHAPE_TRAPS)}, cost ${claude.spent:.4f}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = ROOT / "evals" / "results" / f"router-dev-{stamp}.json"
    out.write_text(json.dumps({"router": router.ROUTER_VERSION, "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
