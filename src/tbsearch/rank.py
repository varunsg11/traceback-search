"""Candidate retrieval and reranking.

For a query (a pasted traceback, optionally with surrounding text):
1. candidates: top-N from BM25 on raw words, BM25 on traceback tokens and (if built) E5;
2. tbsim: every candidate that has a traceback is rescored by traceback similarity
   (similarity.features_traceback_similarity, on per-segment features cached in the Searcher);
3. fusion: reciprocal rank fusion (Cormack et al. 2009) of the available rankings.
Searcher.rankings() returns every ranking (for evaluation and ablations);
Searcher.search() returns the fused top-k (or one ranker's top-k) with metadata and fix information.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config, tbparse
from .bm25 import BM25, as_index, tokenize
from .fixlink import load_fixes
from .similarity import FrameIDF, SegFeatures, SimParams, feature_key, features_traceback_similarity

# k = 60 as in Cormack et al. (2009); a larger k flattens the gap between top ranks.
RRF_K = 60
# Each ablation switches off one part of the traceback similarity (see SimParams).
ABLATIONS = {
    "tbsim_nonorm": {"normalized": False},
    "tbsim_uniform": {"weighting": "uniform"},
    "tbsim_set": {"match": "set"},
}


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    # score(d) = sum over rankings of 1 / (k + rank of d); a ranking that misses d adds nothing.
    # Ties are broken by document index so results are deterministic.
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


@dataclass
class Hit:
    """One search result as shown to the user (rank is 1-based; score is the fused RRF score, or the
    chosen ranker's own score when search() is called with another method)."""

    rank: int
    id: str
    title: str
    url: str
    state: str
    state_reason: str | None
    score: float
    # components: each ranker's score and the parts of the traceback similarity, to explain the hit.
    components: dict = field(default_factory=dict)
    fix: dict | None = None


# Rankers a caller can ask search() for, in the order the page lists them; "rrf" is the fusion.
METHODS = ("bm25_raw", "bm25_tb", "dense", "tbsim", "rrf")


class Searcher:
    """Loads one index from indexes/<name>/ and answers traceback queries against it."""

    def __init__(self, name: str = "default", use_dense: bool = True, n_candidates: int = 100,
                 params: SimParams | None = None, device: str | None = None):
        self.dir = config.INDEXES / name
        cfg_path = self.dir / "config.json"
        if not cfg_path.exists():
            raise SystemExit(f"no index at {self.dir}; run `tbsearch index` first")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.known = frozenset(self.cfg.get("known_packages", []))
        with open(self.dir / "meta.jsonl", encoding="utf-8") as f:
            self.meta = [json.loads(line) for line in f]
        # Row i of meta, both BM25 indexes, segments and dense is the same issue; pos maps an issue id
        # back to its row.
        self.pos = {m["id"]: i for i, m in enumerate(self.meta)}
        # Creation time of every row (ISO 8601 strings sort by time), for time-restricted evaluation.
        self.created = np.array([m["created_at"] for m in self.meta])
        self.bm25_raw = BM25.load(self.dir / "bm25_raw")
        self.bm25_tb = BM25.load(self.dir / "bm25_tb")
        with open(self.dir / "segments.pkl", "rb") as f:
            self.segments = [[tbparse.Segment.from_dict(s) for s in segs] for segs in pickle.load(f)]
        idf = json.loads((self.dir / "idf.json").read_text(encoding="utf-8"))
        self.idf = {"normalized": FrameIDF.from_dict(idf["normalized"]),
                    "raw": FrameIDF.from_dict(idf["raw"])}
        # The E5 model itself is loaded on the first query (see _dense_scores).
        self.dense = None
        if use_dense and (self.dir / "dense.npy").exists():
            self.dense = np.load(self.dir / "dense.npy").astype(np.float32)
            self._model_name, self._model, self._device = self.cfg["dense_model"], None, device
        self.n_candidates = n_candidates
        self.params = params or SimParams()
        self.fixes = load_fixes()
        # feature_key(params) -> {row: [SegFeatures per segment]}, filled lazily. Tuning tries three
        # alphas and the ablations two more settings, so this holds at most a handful of tables.
        self._feats: dict[tuple, dict[int, list[SegFeatures]]] = {}
        # E5 query vectors by encoded text. Tuning runs the same dev queries once per grid setting.
        self._qvecs: dict[str, np.ndarray] = {}

    def doc_features(self, row: int, params: SimParams) -> list[SegFeatures]:
        """Similarity features of one indexed issue's segments (cached)."""
        table = self._feats.setdefault(feature_key(params), {})
        feats = table.get(row)
        if feats is None:
            idf = self.idf["normalized" if params.normalized else "raw"]
            feats = table[row] = [SegFeatures(s, idf, params) for s in self.segments[row]]
        return feats

    def query_features(self, qsegs: list[tbparse.Segment], params: SimParams) -> list[SegFeatures]:
        idf = self.idf["normalized" if params.normalized else "raw"]
        return [SegFeatures(s, idf, params) for s in qsegs]

    # --- query side ---------------------------------------------------------------------
    def parse_query(self, text: str) -> list[tbparse.Segment]:
        segs = tbparse.extract(text)
        tbparse.normalize(segs, self.known)
        return segs

    def _dense_scores(self, text: str) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
        # E5 expects "query: " before queries and "passage: " before documents (see index.py).
        key = "query: " + text[:2000]
        q = self._qvecs.get(key)
        if q is None:
            q = self._model.encode([key], normalize_embeddings=True, convert_to_numpy=True)[0]
            q = q.astype(np.float32)
            if len(self._qvecs) >= 4096:  # bound memory in a long-running server
                self._qvecs.clear()
            self._qvecs[key] = q
        # Both sides are L2-normalized, so the dot product is the cosine similarity. A new array
        # each call, because rankings() writes -inf into it for excluded rows.
        return self.dense @ q

    def _tbsim(self, qsegs, cands, params: SimParams) -> list[tuple[int, float, dict]]:
        # Only candidates that have a traceback and score above 0 enter the tbsim ranking.
        qf = self.query_features(qsegs, params)
        out = []
        for c in cands:
            if not self.segments[c]:
                continue
            s = features_traceback_similarity(qf, self.doc_features(c, params), params)
            if s["score"] > 0:
                out.append((c, s["score"], s))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def rankings(self, text: str, exclude=None, ablations: bool = False,
                 qsegs: list[tbparse.Segment] | None = None) -> tuple[dict[str, list[int]], dict]:
        """All rankings for one query plus per-candidate component scores.

        exclude: rows that may not be returned (a set or a NumPy index array)."""
        exclude = set() if exclude is None else exclude
        n = self.n_candidates
        qsegs = self.parse_query(text) if qsegs is None else qsegs
        ranked: dict[str, list[tuple[int, float]]] = {}
        # Step 1: candidates from each first-stage retriever (top n from each).
        ranked["bm25_raw"] = self.bm25_raw.topk(tokenize(text), n, exclude)
        if qsegs:
            ranked["bm25_tb"] = self.bm25_tb.topk(tbparse.tb_tokens(qsegs), n, exclude)
        if self.dense is not None:
            s = self._dense_scores(text)
            if len(exclude):
                s[as_index(exclude)] = -np.inf
            top = np.argsort(-s)[:n]
            ranked["dense"] = [(int(i), float(s[i])) for i in top]
        # The candidate pool is the union of the first-stage results.
        cands = sorted({d for r in ranked.values() for d, _ in r})
        details: dict[int, dict] = {d: {} for d in cands}
        for name, r in ranked.items():
            for d, sc in r:
                details[d][name] = sc
        if qsegs:
            # Step 2: rescore the pool by traceback similarity (only when the query has a traceback).
            tb = self._tbsim(qsegs, cands, self.params)
            ranked["tbsim"] = [(d, sc) for d, sc, _ in tb]
            for d, sc, comp in tb:
                details[d]["tbsim"] = sc
                details[d]["tb_components"] = comp
            if ablations:
                for name, change in ABLATIONS.items():
                    ranked[name] = [(d, sc) for d, sc, _ in self._tbsim(qsegs, cands,
                                                                       replace(self.params, **change))]
        # Step 3: fuse the first-stage rankings and tbsim with reciprocal rank fusion.
        ids = {name: [d for d, _ in r] for name, r in ranked.items()}
        base = [ids[m] for m in ("bm25_raw", "bm25_tb", "dense") if m in ids]
        ids["rrf"] = [d for d, _ in rrf(base + ([ids["tbsim"]] if "tbsim" in ids else []))]
        if ablations:
            ids["rrf_no_tbsim"] = [d for d, _ in rrf(base)]
            ids["rrf_no_dense"] = [d for d, _ in rrf([ids[m] for m in ("bm25_raw", "bm25_tb", "tbsim")
                                                      if m in ids])]
        return ids, details

    def search(self, text: str, k: int = 10,
               method: str = "rrf") -> tuple[list[Hit], list[tbparse.Segment]]:
        """Top-k hits for a pasted query, plus the parsed query segments (for display).

        method: "rrf" (fused, the default) or one ranker from METHODS. bm25_tb and tbsim need a
        traceback in the query and dense needs an index with embeddings; asking for a ranker that
        did not run raises ValueError naming the ones that did."""
        if method not in METHODS:
            raise ValueError(f"unknown ranker {method!r} (choose from {', '.join(METHODS)})")
        qsegs = self.parse_query(text)
        ids, details = self.rankings(text, qsegs=qsegs)
        if method == "rrf":
            # The same fusion as ids["rrf"], kept with scores and cut to k for display.
            top = rrf([ids[m] for m in ("bm25_raw", "bm25_tb", "dense", "tbsim") if m in ids])[:k]
        elif method in ids:
            top = [(d, details[d][method]) for d in ids[method][:k]]
        else:
            ran = [m for m in METHODS if m in ids]
            raise ValueError(f"ranker {method!r} is not available for this query/index "
                             f"(available: {', '.join(ran)})")
        hits = []
        for rank, (d, score) in enumerate(top, start=1):
            m = self.meta[d]
            hits.append(Hit(rank, m["id"], m["title"], m["url"], m["state"], m.get("state_reason"),
                            score, details.get(d, {}), self.fixes.get(m["id"])))
        return hits, qsegs


NO_FIX = "fix unknown (no linked pull request)"


# One-line fix status for the terminal output.
def fix_summary(fix: dict) -> str:
    if fix.get("fixed_in"):
        return f"fixed in {fix['fixed_in']}"
    if fix.get("status") == "unreleased":
        return "fix merged, not in a release yet"
    return "fix PR found, release unknown"


def format_hits(hits: list[Hit], qsegs: list[tbparse.Segment], method: str = "rrf") -> str:
    lines = []
    # First show how the query was read: the last segment's exception and the three frames nearest it.
    if qsegs:
        last = qsegs[-1]
        frames = [f.key for f in last.matched_frames()][-3:]
        lines.append(f"Parsed: {last.exc_type or '(no exception line)'}: {last.message[:80]}")
        if frames:
            lines.append("  last library frames: " + " -> ".join(frames))
    else:
        lines.append("No Python traceback found in the input; searching the text only.")
    if method != "rrf":  # the fused default prints no ranker line, as before
        lines.append(f"Ranker: {method}")
    for h in hits:
        state = h.state if not h.state_reason else f"{h.state}, {h.state_reason}"
        lines.append(f"{h.rank:>2}. {h.id}  [{state}]  {h.title[:90]}")
        lines.append(f"    {h.url}")
        tb = h.components.get("tb_components")
        if tb:
            lines.append(f"    traceback match {tb['score']:.2f} (frames {tb['frames']:.2f}, "
                         f"type {tb['type']:.1f}, message {tb['message']:.2f})")
        if h.fix:
            lines.append(f"    {fix_summary(h.fix)}  ({h.fix['fix_pr']})")
        else:
            lines.append(f"    {NO_FIX}")
    return "\n".join(lines)


# Per-ranker scores copied into the JSON output; tb_components is reported separately.
_SCORE_KEYS = ("bm25_raw", "bm25_tb", "dense", "tbsim")


def hits_json(hits: list[Hit], qsegs: list[tbparse.Segment], method: str = "rrf") -> dict:
    """The same results as format_hits, as a JSON-ready dict (for `search --json` / `run --json`).

    query.segments lists every parsed segment (oldest first, as Python prints chained exceptions)
    with its library and stdlib frame keys; it is empty when no traceback was found.
    fix is null when no pull request is linked; fixed_in is null when the release is unknown.
    """
    segments = [{"exc_type": s.exc_type or None, "message": s.message, "chained": s.chained,
                 "frames": [f.key for f in s.matched_frames()]} for s in qsegs]
    out = []
    for h in hits:
        fix = None
        if h.fix:
            fix = {"fix_pr": h.fix.get("fix_pr"), "status": h.fix.get("status"),
                   "fixed_in": h.fix.get("fixed_in"), "summary": fix_summary(h.fix)}
        out.append({"rank": h.rank, "id": h.id, "title": h.title, "url": h.url, "state": h.state,
                    "state_reason": h.state_reason, "score": h.score,
                    "scores": {k: h.components[k] for k in _SCORE_KEYS if k in h.components},
                    "traceback_match": h.components.get("tb_components"), "fix": fix})
    return {"query": {"has_traceback": bool(qsegs), "segments": segments}, "method": method,
            "hits": out}
