"""Sparse-matrix BM25 with eager scoring.

All document-term BM25 weights are computed once and stored in a CSC matrix, so scoring a
query is a sum of a few columns (the "eager sparse scoring" idea of bm25s, Lu 2024).
Weights follow Robertson & Zaragoza (2009) with the Lucene IDF, which is never negative:
  idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
  w(t, d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
Each distinct query term counts once (tracebacks repeat frames, e.g. in recursion errors).
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

# Common English words that carry no signal for matching bug reports.
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her his i if "
    "in into is it its me my no not of on or our she so than that the their them then there these "
    "they this to too was we were what when where which while who why will with would you your "
    "also just get got use using used am any some all only very".split()
)
# Identifier-like words of at least two characters, or numbers of any length.
TOKEN = re.compile(r"[a-z_][a-z0-9_]+|\d+")


# Lowercase, cut very long bodies at max_chars, split into tokens and drop stopwords.
def tokenize(text: str, max_chars: int = 20000) -> list[str]:
    return [t for t in TOKEN.findall(text[:max_chars].lower()) if t not in STOPWORDS]


def as_index(exclude) -> np.ndarray:
    """A set or array of row numbers as an integer array, for NumPy fancy indexing."""
    if isinstance(exclude, np.ndarray):
        return exclude
    return np.fromiter(exclude, dtype=np.int64, count=len(exclude))


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.W: sparse.csc_matrix | None = None
        self.n_docs = 0

    def fit(self, docs: list[list[str]]) -> "BM25":
        # Collect (document, term, term frequency) triples, then build the sparse matrix in one go.
        rows, cols, tfs = [], [], []
        dls = np.zeros(len(docs), dtype=np.float32)
        for d, toks in enumerate(docs):
            counts = Counter(toks)
            dls[d] = len(toks)
            for tok, tf in counts.items():
                t = self.vocab.setdefault(tok, len(self.vocab))
                rows.append(d)
                cols.append(t)
                tfs.append(tf)
        self.n_docs = len(docs)
        rows = np.asarray(rows, dtype=np.int32)
        cols = np.asarray(cols, dtype=np.int32)
        tf = np.asarray(tfs, dtype=np.float32)
        # Average length over non-empty documents only.
        nonempty = dls[dls > 0]
        avgdl = float(nonempty.mean()) if len(nonempty) else 1.0
        # Each triple is one distinct (document, term) pair, so counting columns gives document frequency.
        df = np.bincount(cols, minlength=len(self.vocab)).astype(np.float32)
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
        # Length normalization and the final weight, computed for every non-zero entry at once.
        norm = self.k1 * (1 - self.b + self.b * dls[rows] / avgdl)
        w = idf[cols] * tf * (self.k1 + 1) / (tf + norm)
        # Column-major (CSC) storage makes pulling out the query's term columns fast.
        self.W = sparse.csc_matrix((w, (rows, cols)), shape=(self.n_docs, len(self.vocab)),
                                   dtype=np.float32)
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        # A set, so a term repeated in the query counts once; unknown terms are ignored.
        ids = sorted({self.vocab[t] for t in query if t in self.vocab})
        if not ids or self.W is None:
            return np.zeros(self.n_docs, dtype=np.float32)
        # A document's score is the sum of its precomputed weights for the query terms.
        return np.asarray(self.W[:, ids].sum(axis=1)).ravel()

    def topk(self, query: list[str], k: int, exclude=None) -> list[tuple[int, float]]:
        s = self.scores(query)
        # Excluded documents (during evaluation: the query issue and every issue filed after it) get
        # score 0. exclude is a set of rows or a NumPy index array.
        if exclude is not None and len(exclude):
            s[as_index(exclude)] = 0.0
        # Only documents sharing at least one term are returned; the stable sort keeps ties in index order.
        nz = np.flatnonzero(s > 0)
        if len(nz) == 0:
            return []
        if 0 < k < len(nz):
            # Keep only documents scoring at least the k-th best score, then sort those. They stay in
            # index order, so the stable sort gives exactly the full sort's first k, ties included.
            vals = s[nz]
            kth = np.partition(vals, len(vals) - k)[len(vals) - k]
            nz = nz[vals >= kth]
        top = nz[np.argsort(-s[nz], kind="stable")[:k]]
        return [(int(i), float(s[i])) for i in top]

    def save(self, path: Path) -> None:
        # k1 and b are stored with the vocabulary so load() rebuilds the same model.
        path.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(path / "W.npz", self.W)
        (path / "vocab.json").write_text(json.dumps({"k1": self.k1, "b": self.b, "vocab": self.vocab}),
                                         encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25":
        meta = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        obj = cls(meta["k1"], meta["b"])
        obj.vocab = meta["vocab"]
        obj.W = sparse.load_npz(path / "W.npz").tocsc()
        obj.n_docs = obj.W.shape[0]
        return obj
