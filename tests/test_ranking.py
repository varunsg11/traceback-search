# Tests written with help from Claude (AI assistant).
import numpy as np
import pytest

from tbsearch import tbparse
from tbsearch.bm25 import BM25, tokenize
from tbsearch.corpus import parse_duplicate
from tbsearch.fixlink import closing_references
from tbsearch.metrics import hit_at_k, ndcg_at_k, reciprocal_rank
from tbsearch.rank import rrf
from tbsearch.similarity import (FrameIDF, SimParams, frame_weights, traceback_similarity,
                                 weighted_edit_similarity)


def seg(frames, exc="ValueError", msg="bad value"):
    s = tbparse.Segment(exc, msg, [tbparse.Frame(f"/x/site-packages/{m.replace('.', '/')}.py", fn)
                                   for m, fn in frames])
    tbparse.normalize([s])
    return s


def test_edit_similarity_bounds():
    a, w = ["a", "b", "c"], np.ones(3)
    assert weighted_edit_similarity(a, w, a, w) == pytest.approx(1.0)
    assert weighted_edit_similarity(a, w, ["x", "y"], np.ones(2)) == 0.0
    mid = weighted_edit_similarity(a, w, ["a", "b", "z"], w)
    assert 0 < mid < 1


def test_position_weight_favors_frames_near_the_exception():
    w = frame_weights(["a", "b", "c"], None, SimParams(alpha=1.0))
    assert w[2] > w[1] > w[0]
    base = ["p.a:f", "p.b:g", "p.c:h"]
    near = weighted_edit_similarity(base, w, ["q.z:z", "p.b:g", "p.c:h"], w)
    far = weighted_edit_similarity(base, w, ["p.a:f", "p.b:g", "q.z:z"], w)
    assert near > far


def test_traceback_similarity_prefers_same_bug():
    q = seg([("pandas.core.apply", "agg"), ("pandas.core.reshape.concat", "concat")])
    same = seg([("pandas.core.apply", "agg"), ("pandas.core.reshape.concat", "concat")])
    other = seg([("numpy.core.fromnumeric", "sum")], exc="TypeError", msg="unsupported operand")
    idf = FrameIDF.fit([[f.key for f in s.frames] for s in (q, same, other)])
    assert traceback_similarity([q], [same], idf)["score"] > traceback_similarity([q], [other], idf)["score"]


def test_bm25_ranks_matching_doc_first():
    docs = [tokenize("pandas groupby agg fails with ValueError"), tokenize("numpy sum overflow"),
            tokenize("docs typo in readme")]
    bm = BM25().fit(docs)
    top = bm.topk(tokenize("ValueError in groupby agg"), 3)
    assert top[0][0] == 0
    assert all(d != 0 for d, _ in bm.topk(tokenize("ValueError in groupby agg"), 3, exclude={0}))


def test_duplicate_and_closing_patterns():
    assert parse_duplicate("Duplicate of #123", "a/b") == "a/b#123"
    assert parse_duplicate("duplicate of numpy/numpy#9", "a/b") == "numpy/numpy#9"
    assert parse_duplicate("Duplicate of https://github.com/x/y/issues/5", "a/b") == "x/y#5"
    assert parse_duplicate("I think this might be a duplicate of #1", "a/b") is None


def test_parse_closing_duplicate():
    from tbsearch.corpus import parse_closing_duplicate as pcd

    assert pcd("Thanks! Closing as a duplicate of #42.", "a/b") == "a/b#42"
    assert pcd("This is a duplicate of https://github.com/x/y/issues/7, so closing", "a/b") == "x/y#7"
    assert pcd("Possible duplicate of #1?", "a/b") is None
    assert pcd("I think this might be a duplicate of #1", "a/b") is None
    assert pcd("Not a duplicate of #3, reopening", "a/b") is None
    assert pcd("Closing, see #5", "a/b") is None
    assert closing_references("Fixes #10, closes pandas-dev/pandas#11. Also see #12", "a/b") == \
        ["a/b#10", "pandas-dev/pandas#11"]


def test_metrics_and_rrf():
    assert reciprocal_rank([5, 3, 9], {3}) == 0.5
    assert hit_at_k([5, 3, 9], {9}, 2) == 0.0 and hit_at_k([5, 3, 9], {9}, 3) == 1.0
    assert ndcg_at_k([3], {3}) == 1.0
    fused = rrf([[1, 2, 3], [3, 2, 1], [2]])
    assert fused[0][0] == 2


def _reference_edit_similarity(a, wa, b, wb):
    # The original indexed loop, kept as a reference for the faster _edit_dp.
    wa_l, wb_l = [float(x) for x in wa], [float(x) for x in wb]
    total = sum(wa_l) + sum(wb_l)
    if total == 0 or not set(a) & set(b):
        return 0.0
    m = len(b)
    prev = [0.0] * (m + 1)
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + wb_l[j - 1]
    for i in range(1, len(a) + 1):
        ai, wai = a[i - 1], wa_l[i - 1]
        cur = [prev[0] + wai] + [0.0] * m
        for j in range(1, m + 1):
            wbj = wb_l[j - 1]
            sub = prev[j - 1] + (abs(wai - wbj) if ai == b[j - 1] else wai + wbj)
            dele = prev[j] + wai
            ins = cur[j - 1] + wbj
            cur[j] = sub if sub < dele and sub < ins else (dele if dele < ins else ins)
        prev = cur
    return max(0.0, 1.0 - prev[m] / total)


def test_edit_similarity_matches_reference_exactly():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = list(rng.choice(list("abcdefg"), rng.integers(1, 12)))
        b = list(rng.choice(list("abcdefg"), rng.integers(1, 12)))
        wa, wb = rng.random(len(a)) * 3, rng.random(len(b)) * 3
        assert weighted_edit_similarity(a, wa, b, wb) == _reference_edit_similarity(a, wa, b, wb)


def test_bm25_topk_keeps_full_sort_order_with_ties():
    # Many tied scores around the cut: partial selection must give the stable full sort's top k.
    docs = [["x"] * (1 + i % 3) + ["pad"] * (i % 5) for i in range(60)]
    bm = BM25().fit(docs)
    s = bm.scores(["x"])
    full = [int(i) for i in np.argsort(-s, kind="stable") if s[i] > 0]
    for k in (1, 5, 7, 20, 59, 60, 100):
        assert [d for d, _ in bm.topk(["x"], k)] == full[:k]
    assert [d for d, _ in bm.topk(["x"], 0)] == []


def test_cached_features_follow_params():
    from dataclasses import replace

    from tbsearch.similarity import SegFeatures, feature_key, features_traceback_similarity

    q = seg([("pandas.core.apply", "agg"), ("pandas.core.reshape.concat", "concat")])
    d = seg([("pandas.core.apply", "agg"), ("pandas.core.frame", "f"), ("pandas.core.reshape.concat", "concat")])
    idf = FrameIDF.fit([[f.key for f in s.frames] for s in (q, d)])
    for p in (SimParams(), SimParams(alpha=2.0), SimParams(weighting="uniform"), SimParams(match="set"),
              replace(SimParams(), w_frames=0.8, w_type=0.1, w_message=0.1)):
        got = features_traceback_similarity([SegFeatures(q, idf, p)], [SegFeatures(d, idf, p)], p)
        assert got == traceback_similarity([q], [d], idf, p)
    # Features differ when alpha changes, so the Searcher's cache is keyed by it.
    assert feature_key(SimParams(alpha=1.0)) != feature_key(SimParams(alpha=2.0))
    assert feature_key(SimParams(w_frames=0.4)) == feature_key(SimParams(w_frames=0.8))
