"""Review the answers that got a thumbs up, and turn the good ones into examples. Free.

    python scripts/review_feedback.py                 # list what's waiting
    python scripts/review_feedback.py approve 123     # checks and runs its SQL first
    python scripts/review_feedback.py reject 123

An approved answer joins the examples the SQL writer sees (the 5 closest to each question),
next to the hand-written ones in src/agent/examples.py. Nothing joins without a review.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import memory  # noqa: E402
from safe_sql import safe_execute  # noqa: E402


def main(argv: list[str]) -> int:
    store = memory.get_store()
    if not argv:
        items = memory.review_queue(store)
        if not items:
            print("Nothing is waiting for review.")
        for item in items:
            v = item.value
            print(f"[{item.key}] {v['at']}\n  Q:   {v['question']}\n  A:   {v['answer'][:300]}\n"
                  f"  SQL: {' '.join(v['sql'].split())}\n")
        return 0
    if len(argv) != 2 or argv[0] not in ("approve", "reject"):
        print(__doc__)
        return 1
    action, key = argv
    item = store.get(memory.REVIEW_NS, key)
    if item is None:
        print(f"Nothing is waiting under {key}.")
        return 1
    if action == "reject":
        memory.reject(store, key)
        print("[OK] removed from the queue")
        return 0
    res = safe_execute(item.value["sql"], max_rows=5)
    if not res.ok:
        print(f"[REFUSED] its SQL doesn't run now: {res.error}")
        return 1
    memory.approve(store, key)
    print("[OK] approved: the SQL writer now sees it among the examples")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
