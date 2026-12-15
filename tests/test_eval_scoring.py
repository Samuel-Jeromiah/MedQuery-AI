"""Offline tests for the Part 4 scorer (evals/scoring.py)."""
from decimal import Decimal

import pytest

from evals.scoring import score

TOP = {"columns": ["name", "n"], "rows": [["Frontiers in immunology", 1576], ["Cancers", 437]]}


@pytest.mark.parametrize("pred, right, reason", [
    ({"columns": ["journal", "articles"], "rows": [["Cancers", 437], ["Frontiers in immunology", 1576]]},
     True, "same rows"),                                                   # other names, other row order
    ({"columns": ["articles", "journal"], "rows": [[1576, "Frontiers in immunology"], [437, "Cancers"]]},
     True, "same rows"),                                                   # other column order
    ({"columns": ["rank", "journal", "articles"], "rows": [[1, "Frontiers in immunology", 1576], [2, "Cancers", 437]]},
     True, "same rows"),                                                   # an extra column
    ({"columns": ["journal"], "rows": [["Frontiers in immunology"], ["Cancers"]]},
     False, "1 columns instead of at least 2"),                            # the counts are missing
    ({"columns": ["journal", "articles"], "rows": [["Frontiers in immunology", 1576]]},
     False, "1 rows instead of 2"),
    ({"columns": ["journal", "articles"], "rows": [["Frontiers in immunology", 1576], ["Cancers", 438]]},
     False, "different values"),                                           # counts must be exact
    ({"columns": ["journal", "articles"], "rows": [["frontiers in immunology", 1576], ["Cancers", 437]]},
     False, "different values"),                                           # so must text
    (None, False, "no result"),
])
def test_rows_must_match(pred, right, reason):
    assert score(TOP, pred) == (right, reason)


def test_rounded_numbers_are_close_enough():
    gold = {"columns": ["round"], "rows": [[Decimal("36.7")]]}
    assert score(gold, {"columns": ["pct"], "rows": [[36.6503]]})[0]
    assert score(gold, {"columns": ["pct"], "rows": [[36.7]]})[0]
    assert not score(gold, {"columns": ["pct"], "rows": [[36.9]]})[0]
    assert score({"columns": ["count"], "rows": [[1874]]}, {"columns": ["n"], "rows": [[1874.0]]})[0]


def test_a_single_number_can_sit_next_to_other_columns():
    gold = {"columns": ["count"], "rows": [[78]]}
    assert score(gold, {"columns": ["author", "articles"], "rows": [["Melero, Ignacio", 78]]})[0]
