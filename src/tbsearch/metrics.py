"""Ranking metrics with binary relevance.

Recall@k here is the "recall rate" used in duplicate bug-report retrieval (e.g. Sun et al. 2011):
the share of queries with at least one relevant issue in the top k.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import math

import numpy as np
from scipy.stats import wilcoxon


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return float(any(d in relevant for d in ranked[:k]))


def ndcg_at_k(ranked: list, relevant: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def per_query(ranked: list, relevant: set) -> dict:
    return {"rr": reciprocal_rank(ranked, relevant), "r1": hit_at_k(ranked, relevant, 1),
            "r10": hit_at_k(ranked, relevant, 10), "ndcg10": ndcg_at_k(ranked, relevant, 10)}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "MRR": float(np.mean([r["rr"] for r in rows])),
            "R@1": float(np.mean([r["r1"] for r in rows])),
            "R@10": float(np.mean([r["r10"] for r in rows])),
            "nDCG@10": float(np.mean([r["ndcg10"] for r in rows]))}


def paired_wilcoxon(a: list[float], b: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value; None when every pair is tied."""
    diffs = np.asarray(a) - np.asarray(b)
    if len(diffs) < 2 or np.allclose(diffs, 0):
        return None
    return float(wilcoxon(a, b, zero_method="wilcox").pvalue)
