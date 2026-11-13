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
