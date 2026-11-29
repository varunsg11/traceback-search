# Tests for backport detection and the manual fix-link check.
# Written with help from Claude (AI assistant).
import csv

from tbsearch.fixlink import BACKPORT_REF, SQUASH_SUFFIX, score_check, wilson


def test_backport_patterns():
    assert BACKPORT_REF.findall("Merge pull request #33293 from charris/backport-33277") == ["33277"]
    assert BACKPORT_REF.findall("Backport PR #52154 on branch 2.0.x (BUG: x)") == ["52154"]
    assert BACKPORT_REF.findall("Backport of #24450.") == ["24450"]
    # Branch names and versions are not PR numbers.
    assert BACKPORT_REF.findall("Backport 2.0.x fixes") == []


def test_squash_suffix_keeps_both_numbers():
    m = SQUASH_SUFFIX.search("DOC Backport news update for 1.9.1 (#34924) (#34927)")
    assert m and "#34924" in m[1] and "#34927" in m[1]
    assert SQUASH_SUFFIX.search("Merge pull request #1 from a/b") is None


def test_score_check(tmp_path):
    p = tmp_path / "c.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["issue_url", "via", "pr_fixes_issue", "fixed_in_correct"])
        w.writerows([["a", "mainline", "y", "y"], ["b", "backport", "y", "n"], ["c", "mainline", "?", ""]])
    res = score_check(p)
    assert res["pr_fixes_issue"] == {"checked": 2, "correct": 2, "accuracy": 1.0, "wilson95": wilson(2, 2),
                                     "cannot_tell": 1}
    assert res["fixed_in_correct"]["accuracy"] == 0.5
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.9 < hi < 0.97
