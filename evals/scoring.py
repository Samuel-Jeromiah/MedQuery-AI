"""Execution accuracy: does an answer's result have the same rows as the gold answer's?

The rules, strict where it matters and fair where wording can differ:
- Row order and column names are ignored.
- Every gold column must be found in the answer. Extra columns are allowed (an answer may put
  the title next to a count); missing ones are not (a question that asks for the gain needs it).
- The number of rows must be the same.
- Whole numbers must be equal. Other numbers may differ by up to 0.06, so 36.65 and 36.7 both
  match a percentage the question asks to round to one decimal. Text must match exactly.
"""
from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any

TOLERANCE = 0.06


def _norm(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return int(f) if f.is_integer() else f
    return str(v).strip()


def _same(a: Any, b: Any) -> bool:
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(a - b) <= TOLERANCE
    return a == b


def _rows_match(gold_rows: list[list], pred_rows: list[list]) -> bool:
    unused = list(pred_rows)
    for g in gold_rows:
        for i, p in enumerate(unused):
            if all(_same(x, y) for x, y in zip(g, p)):
                del unused[i]
                break
        else:
            return False
    return not unused


def score(gold: dict, pred: dict | None) -> tuple[bool, str]:
    """(right, reason). gold and pred are {"columns": [...], "rows": [[...], ...]}."""
    if pred is None or pred.get("rows") is None:
        return False, "no result"
    gold_rows = [[_norm(v) for v in r] for r in gold["rows"]]
    pred_rows = [[_norm(v) for v in r] for r in pred["rows"]]
    if len(pred_rows) != len(gold_rows):
        return False, f"{len(pred_rows)} rows instead of {len(gold_rows)}"
    k, m = len(gold["columns"]), len(pred["columns"])
    if m < k:
        return False, f"{m} columns instead of at least {k}"
    for cols in itertools.permutations(range(m), k):
        if _rows_match(gold_rows, [[r[i] for i in cols] for r in pred_rows]):
            return True, "same rows"
    return False, "different values"
