"""TraceSim-style traceback similarity.

Frame weight = position weight x rarity weight.
- Position: Python prints the most recent call last, so the frame nearest the exception
  (the last one) gets weight 1 and earlier frames decay as 1 / (1 + d)^alpha.
- Rarity: IDF of the frame key over the corpus, so frames that appear in many unrelated
  tracebacks (e.g. pandas.core.frame:__getitem__) count less.
Two frame sequences are compared with a weighted edit distance, following TraceSim
(Vasiliev et al. 2020, arXiv:2009.12590): deleting or inserting a frame costs its weight, a
match costs the difference of the two weights, a substitution costs both weights. The
similarity is 1 - distance / (total weight of both sequences), in [0, 1].

The final traceback score mixes frame similarity, exception-type agreement and message
overlap, and takes the best pair over all segments of the query and the candidate.
Ablation switches: normalized=False uses printed paths instead of modules, weighting="uniform"
drops both weights, match="set" replaces alignment with weighted set overlap.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .tbparse import Segment, message_tokens

MAX_FRAMES = 60  # recursion errors can print hundreds of identical frames


@dataclass
class SimParams:
    alpha: float = 1.0          # position decay
    # score = w_frames * frames + w_type * type + w_message * message. evaluate.py tunes alpha and
    # w_frames on the dev split and splits the remaining weight equally between type and message.
    w_frames: float = 0.6
    w_type: float = 0.2
    w_message: float = 0.2
    weighting: str = "tracesim"  # tracesim | uniform
    match: str = "align"         # align | set
    normalized: bool = True


class FrameIDF:
    def __init__(self, df: Counter, n_docs: int):
        self.df, self.n = df, max(n_docs, 1)
        # A key no indexed issue contains gets the highest IDF, the same as df = 0.
        self.default = math.log((self.n + 1) / 1) + 1.0

    @classmethod
    def fit(cls, docs_frame_keys: Iterable[Iterable[str]]) -> "FrameIDF":
        df, n = Counter(), 0
        for keys in docs_frame_keys:
            # set(): a frame counts once per document, however often it repeats.
            df.update(set(keys))
            n += 1
        return cls(df, n)

    # Smoothed IDF: log((N + 1) / (df + 1)) + 1, which is always at least 1.
    def __call__(self, key: str) -> float:
        d = self.df.get(key)
        return self.default if d is None else math.log((self.n + 1) / (d + 1)) + 1.0

    def to_dict(self) -> dict:
        return {"n": self.n, "df": dict(self.df)}

    @classmethod
    def from_dict(cls, d: dict) -> "FrameIDF":
        return cls(Counter(d["df"]), d["n"])


def frame_keys(seg: Segment, normalized: bool = True) -> list[str]:
    if normalized:
        keys = [f.key for f in seg.matched_frames() if f.module]
    else:
        keys = [f.raw_key for f in seg.frames]
    # Keep the frames nearest the exception (the end of the list).
    return keys[-MAX_FRAMES:]


def frame_weights(keys: list[str], idf: FrameIDF | None, p: SimParams) -> np.ndarray:
    n = len(keys)
    if p.weighting == "uniform" or n == 0:
        return np.ones(n)
    dist = np.arange(n - 1, -1, -1, dtype=float)  # 0 for the last (most recent) frame
    # alpha sets how fast weight falls off: the frame d steps above the exception gets 1 / (1 + d)^alpha.
    pos = 1.0 / (1.0 + dist) ** p.alpha
    rare = np.array([idf(k) for k in keys]) if idf is not None else np.ones(n)
    return pos * rare


def weighted_edit_similarity(a: list[str], wa: np.ndarray, b: list[str], wb: np.ndarray) -> float:
    wa_l, wb_l = [float(x) for x in wa], [float(x) for x in wb]
    total = sum(wa_l) + sum(wb_l)
    if total == 0 or not set(a) & set(b):
        return 0.0  # no shared frame: the cheapest edit deletes and inserts everything
    # Edit-distance dynamic program that keeps only the previous row. After row i, prev[j] is the
    # cheapest cost of turning the first i frames of a into the first j frames of b.
    m = len(b)
    prev = [0.0] * (m + 1)
    # Row 0: turning no frames into b[:j] means inserting each of those frames.
    for j in range(1, m + 1):
        prev[j] = prev[j - 1] + wb_l[j - 1]
    for i in range(1, len(a) + 1):
        ai, wai = a[i - 1], wa_l[i - 1]
        cur = [prev[0] + wai] + [0.0] * m
        for j in range(1, m + 1):
            wbj = wb_l[j - 1]
            # Same frame: pay only the weight difference. Different frames: pay both weights.
            sub = prev[j - 1] + (abs(wai - wbj) if ai == b[j - 1] else wai + wbj)
            dele = prev[j] + wai
            ins = cur[j - 1] + wbj
            # The cheapest of the three moves.
            cur[j] = sub if sub < dele and sub < ins else (dele if dele < ins else ins)
        prev = cur
    return max(0.0, 1.0 - prev[m] / total)


def weighted_set_similarity(a: list[str], wa: np.ndarray, b: list[str], wb: np.ndarray) -> float:
    da, db = {}, {}
    # A frame that occurs more than once keeps its largest weight.
    for k, w in zip(a, wa):
        da[k] = max(da.get(k, 0.0), w)
    for k, w in zip(b, wb):
        db[k] = max(db.get(k, 0.0), w)
    # Weighted Jaccard: sum of the smaller weight over sum of the larger weight, per frame key.
    keys = set(da) | set(db)
    num = sum(min(da.get(k, 0.0), db.get(k, 0.0)) for k in keys)
    den = sum(max(da.get(k, 0.0), db.get(k, 0.0)) for k in keys)
    return num / den if den else 0.0


def segment_similarity(q: Segment, d: Segment, idf: FrameIDF | None, p: SimParams) -> dict:
    qa, da = frame_keys(q, p.normalized), frame_keys(d, p.normalized)
    wq, wd = frame_weights(qa, idf, p), frame_weights(da, idf, p)
    if qa and da:
        fn = weighted_edit_similarity if p.match == "align" else weighted_set_similarity
        frames = fn(qa, wq, da, wd)
    else:
        frames = 0.0
    # Exception type: 1.0 for the same full name, 0.8 when only the short name matches
    # (pandas.errors.ParserError vs ParserError).
    if q.exc_type and d.exc_type:
        typ = 1.0 if q.exc_type == d.exc_type else (0.8 if q.exc_short == d.exc_short else 0.0)
    else:
        typ = 0.0
    # Message: Jaccard overlap of the normalized message words.
    mq = set(message_tokens(q.message, p.normalized))
    md = set(message_tokens(d.message, p.normalized))
    msg = len(mq & md) / len(mq | md) if (mq or md) else 0.0
    score = p.w_frames * frames + p.w_type * typ + p.w_message * msg
    return {"score": score, "frames": frames, "type": typ, "message": msg}


def traceback_similarity(qsegs: list[Segment], dsegs: list[Segment], idf: FrameIDF | None,
                         p: SimParams | None = None) -> dict:
    """Best segment pair between a query and a candidate."""
    p = p or SimParams()
    best = {"score": 0.0, "frames": 0.0, "type": 0.0, "message": 0.0}
    # Chained exceptions give several segments; the best-matching pair decides the score.
    for q in qsegs:
        for d in dsegs:
            s = segment_similarity(q, d, idf, p)
            if s["score"] > best["score"]:
                best = s
    return best
