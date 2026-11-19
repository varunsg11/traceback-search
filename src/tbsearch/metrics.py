"""Ranking metrics with binary relevance.

Recall@k here is the "recall rate" used in duplicate bug-report retrieval (e.g. Sun et al. 2011):
the share of queries with at least one relevant issue in the top k.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import math

import numpy as np
from scipy.stats import wilcoxon


# 1 / rank of the first relevant issue, or 0 if none is ranked. MRR is its mean over queries.
def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


# 1.0 if any relevant issue is in the top k, else 0.0. Recall@k is its mean over queries.
def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return float(any(d in relevant for d in ranked[:k]))


# nDCG@k with binary gains: DCG of this ranking divided by the DCG of an ideal ranking that puts
# every relevant issue first. Rank i is discounted by log2(i + 1).
def ndcg_at_k(ranked: list, relevant: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


# The keys rr / r1 / r10 / ndcg10 are what summarize() and evaluate.py read back.
def per_query(ranked: list, relevant: set) -> dict:
    return {"rr": reciprocal_rank(ranked, relevant), "r1": hit_at_k(ranked, relevant, 1),
            "r10": hit_at_k(ranked, relevant, 10), "ndcg10": ndcg_at_k(ranked, relevant, 10)}


# Mean of each per-query metric over all queries.
def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "MRR": float(np.mean([r["rr"] for r in rows])),
            "R@1": float(np.mean([r["r1"] for r in rows])),
            "R@10": float(np.mean([r["r10"] for r in rows])),
            "nDCG@10": float(np.mean([r["ndcg10"] for r in rows]))}


def paired_wilcoxon(a: list[float], b: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value; None when every pair is tied."""
    # a and b hold one score per query, in the same query order.
    diffs = np.asarray(a) - np.asarray(b)
    if len(diffs) < 2 or np.allclose(diffs, 0):
        return None
    # zero_method="wilcox" drops tied pairs (queries where both methods score the same).
    return float(wilcoxon(a, b, zero_method="wilcox").pvalue)
