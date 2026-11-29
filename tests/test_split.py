# Tests for leakage-resistant evaluation splits (duplicate families never span dev and test).
# Written with help from Claude (AI assistant).
from tbsearch.evaluate import families, split_queries


def test_families_join_chains():
    pairs = [{"query": "r#2", "original": "r#1"}, {"query": "r#3", "original": "r#2"},
             {"query": "r#9", "original": "r#8"}]
    fam = families(pairs)
    assert fam["r#1"] == fam["r#2"] == fam["r#3"]
    assert fam["r#9"] == fam["r#8"] != fam["r#1"]


def test_family_split_keeps_families_whole():
    # Family A has queries at t=1 and t=4; a per-query split with dev_frac 0.5 puts them on both sides.
    qs = [{"query": "q1", "family": "A", "created_at": "1"}, {"query": "q2", "family": "B", "created_at": "2"},
          {"query": "q3", "family": "C", "created_at": "3"}, {"query": "q4", "family": "A", "created_at": "4"}]
    _, _, by_query = split_queries(qs, 0.5, "query")
    assert by_query["families_in_both_splits"] == 1
    dev, test, by_family = split_queries(qs, 0.5, "family")
    assert by_family["families_in_both_splits"] == 0
    assert {q["query"] for q in dev} == {"q1", "q4"} and len(test) == 2
