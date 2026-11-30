"""Web demo: a FastAPI app that serves one static page and a small JSON API.

  GET  /              the page (static/index.html)
  GET  /api/info      corpus statistics, the list of rankers, the latest evaluation run
  GET  /api/examples  tracebacks taken from the corpus, to try without pasting
  POST /api/search    {"text", "k", "exclude_id"} -> every ranking for the query

The payload builders (info_payload, examples_payload, search_payload) do not import FastAPI,
so they are tested directly.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config, tbparse
from .corpus import read_jsonl
from .rank import Searcher
from .similarity import SegFeatures, features_similarity, frame_keys

STATIC = Path(__file__).parent / "static"
# Order shown in the page; "rrf" is the fused ranking, "bm25_raw" the keyword baseline.
METHODS = ["bm25_raw", "bm25_tb", "dense", "tbsim", "rrf"]
# Longest query text accepted; longer pastes are cut.
MAX_TEXT = 200_000


# JSON view of a parsed segment for the page (message cut at 400 characters).
def _segment_view(seg: tbparse.Segment) -> dict:
    return {"exc_type": seg.exc_type, "message": seg.message[:400], "chained": seg.chained,
            "frames": [{"module": f.module, "func": f.func_short, "kind": f.kind, "key": f.key,
                        "path": f.path, "lineno": f.lineno} for f in seg.frames]}


def _best_match(searcher: Searcher, qsegs: list[tbparse.Segment], doc: int,
                qfeats: list[SegFeatures] | None = None) -> dict | None:
    """The candidate segment that scores highest against the query, with its shared frames.

    qfeats: the query's similarity features, when the caller already computed them."""
    p = searcher.params
    if qfeats is None:
        qfeats = searcher.query_features(qsegs, p)
    best, best_score = None, -1.0
    for q, qf in zip(qsegs, qfeats):
        for d, df in zip(searcher.segments[doc], searcher.doc_features(doc, p)):
            s = features_similarity(qf, df, p)["score"]
            if s > best_score:
                best, best_score = (q, d), s
    if best is None:
        return None
    q, d = best
    # Mark the candidate's library and stdlib frames that also appear in the query; the page
    # highlights them.
    shared = set(frame_keys(q, True))
    view = _segment_view(d)
    for f in view["frames"]:
        f["shared"] = f["kind"] in ("lib", "stdlib") and f["key"] in shared
    view["n_shared"] = sum(f["shared"] for f in view["frames"])
    return view


def load_relevance(processed: Path | None = None) -> dict[str, set[str]]:
    """query issue id -> ids that maintainers marked as the same bug (from duplicates.jsonl)."""
    from .evaluate import load_queries

    return {q["query"]: set(q["relevant"]) for q in load_queries(processed or config.PROCESSED)}


def search_payload(searcher: Searcher, text: str, k: int = 10, exclude_id: str | None = None,
                   relevance: dict[str, set[str]] | None = None) -> dict:
    """Top-k of every ranker for one query, plus what is needed to explain each hit.

    exclude_id hides one issue from the results. The page sends it when the query is an example
    taken from that issue, the same way the evaluation removes the query issue from the index.
    """
    # Clamp k to 1..50.
    k = max(1, min(int(k), 50))
    text = text[:MAX_TEXT]
    t0 = time.perf_counter()
    qsegs = searcher.parse_query(text)
    exclude = {searcher.pos[exclude_id]} if exclude_id in searcher.pos else set()
    ids, details = searcher.rankings(text, exclude=exclude, qsegs=qsegs)
    ms = (time.perf_counter() - t0) * 1000

    methods = {m: ids[m][:k] for m in METHODS if m in ids}
    # Rank of each document in each full ranking (not only the top k), so the page can show where a
    # hit sits in the other rankers.
    ranks = {m: {d: r for r, d in enumerate(ids[m], start=1)} for m in methods}
    known = (relevance or {}).get(exclude_id or "", set())
    qfeats = searcher.query_features(qsegs, searcher.params) if qsegs else None
    # One entry per issue that appears in any ranker's top k.
    hits = {}
    for d in sorted({d for top in methods.values() for d in top}):
        meta, det = searcher.meta[d], details.get(d, {})
        fix = searcher.fixes.get(meta["id"])
        hits[meta["id"]] = {
            "id": meta["id"], "repo": meta["repo"], "number": meta["number"], "title": meta["title"],
            "url": meta["url"], "state": meta["state"], "state_reason": meta.get("state_reason"),
            "created_at": meta.get("created_at"),
            "ranks": {m: ranks[m][d] for m in methods if d in ranks[m]},
            "tb": {key: round(det["tb_components"][key], 4)
                   for key in ("score", "frames", "type", "message")} if "tb_components" in det else None,
            "match": _best_match(searcher, qsegs, d, qfeats) if qsegs and searcher.segments[d] else None,
            "fix": {"status": fix["status"], "fixed_in": fix.get("fixed_in"), "fix_pr": fix["fix_pr"],
                    "prs": [{"repo": p["repo"], "pr": p["pr"], "url": p["url"],
                             "merged_at": p.get("merged_at")} for p in fix["prs"]]} if fix else None,
            "known_duplicate": meta["id"] in known,
        }
    return {"ms": round(ms, 1), "n_docs": len(searcher.meta) - len(exclude),
            "query": [_segment_view(s) for s in qsegs],
            "methods": {m: [searcher.meta[d]["id"] for d in top] for m, top in methods.items()},
            "hits": hits, "excluded": exclude_id if exclude else None,
            # rank of each maintainer-marked duplicate in every ranker (None: not in the top 100)
            "known_duplicates": {i: {m: ranks[m].get(searcher.pos[i]) for m in methods}
                                 for i in sorted(known) if i in searcher.pos}}


# Example shown first in the demo, chosen by hand (Nov 29). The top query by fused-vs-BM25 gain,
# pandas#39126, finds #38947, whose only closing PR (#46451) just adds a test, so its "fixed in"
# release is wrong. pandas#56777 finds #55069, fixed by a bug-fix PR backported to 2.2.1.
DEMO_LEAD = ["pandas-dev/pandas#56777"]


def demo_order(index: str) -> list[str]:
    """Test queries of the latest evaluation, those where the fused ranking does best against the
    BM25 baseline first (after DEMO_LEAD). Used only to choose the example buttons; the page's
    numbers section still shows the averages over all test queries."""
    ev = _latest_eval(index)
    path = config.RUNS / ev["name"] / "per_query.jsonl" if ev else None
    if not path or not path.exists():
        return []
    rows = list(read_jsonl(path))
    # Largest gain of fused over BM25 first; keep only queries where fused ranks a relevant issue in
    # the top 3 (reciprocal rank >= 1/3).
    rows.sort(key=lambda r: (-(r["rrf"]["rr"] - r["bm25_raw"]["rr"]), -r["rrf"]["rr"]))
    good = [r["query"] for r in rows if r["rrf"]["rr"] >= 1 / 3]
    lead = [q for q in DEMO_LEAD if q in good]
    return lead + [q for q in good if q not in lead]


def examples_payload(searcher: Searcher, relevance: dict[str, set[str]] | None = None,
                     n: int = 4, preferred: list[str] | None = None) -> list[dict]:
    """Tracebacks from indexed issues, at most one per exception type, spread over repositories.
    `preferred` ids come first (see demo_order), then other duplicate-marked issues, because for
    those we know which issue the search should find."""
    relevance = relevance or {}
    rank = {i: r for r, i in enumerate(preferred or [])}
    order = sorted(range(len(searcher.meta)),
                   key=lambda d: (rank.get(searcher.meta[d]["id"], len(rank)),
                                  searcher.meta[d]["id"] not in relevance, d))
    # At most one example per exception type and, until every repo has one, per repo.
    n_repos = len({m["repo"] for m in searcher.meta})
    picked, seen_types, seen_repos = [], set(), set()
    for d in order:
        segs = searcher.segments[d]
        # Skip issues whose last traceback lacks raw text, library frames or an exception line.
        if not segs or not segs[-1].raw or not segs[-1].matched_frames() or not segs[-1].exc_type:
            continue
        last, repo = segs[-1], searcher.meta[d]["repo"]
        if last.exc_type in seen_types or (repo in seen_repos and len(seen_repos) < min(n, n_repos)):
            continue
        seen_types.add(last.exc_type)
        seen_repos.add(repo)
        meta = searcher.meta[d]
        picked.append({"id": meta["id"], "exc_type": last.exc_type,
                       "text": "\n\n".join(s.raw for s in segs),
                       "has_known_duplicate": meta["id"] in relevance})
        if len(picked) == n:
            break
    return picked


def _latest_eval(index: str) -> dict | None:
    """The newest runs/<name>/metrics.json computed on this index with all duplicate labels
    (runs made with --labels strict are a robustness check, not the headline table).
    Leak-free runs (family split, only issues filed before the query as candidates) win over
    older or --candidates all runs, whatever their age."""
    # Newest run first, by file modification time.
    runs = sorted(config.RUNS.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    summaries = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in runs]
    usable = [(p, s) for p, s in summaries if s.get("index") == index and s.get("labels", "all") == "all"]
    leak_free = [(p, s) for p, s in usable
                 if s.get("candidates") == "before" and s.get("split", {}).get("split") == "family"]
    for path, summary in (leak_free or usable)[:1]:
        return {"name": path.parent.name, "n_test": summary["n_test"], "n_dev": summary["n_dev"],
                "mode": summary["mode"], "metrics": summary["metrics"],
                "params": summary.get("params"),
                "cross_repo_queries": summary.get("cross_repo_queries"),
                "leak_free": bool(leak_free)}
    return None


def info_payload(searcher: Searcher, index: str) -> dict:
    stats_path = Path(searcher.cfg.get("processed", config.PROCESSED)) / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    # Count fix links by status for the corpus panel.
    fixes = {"released": 0, "unreleased": 0, "unknown": 0}
    for f in searcher.fixes.values():
        fixes[f["status"]] = fixes.get(f["status"], 0) + 1
    return {"index": index, "n_docs": len(searcher.meta),
            "n_with_traceback": sum(bool(s) for s in searcher.segments),
            "repos": sorted({m["repo"] for m in searcher.meta}),
            "dense_model": searcher.cfg.get("dense_model") if searcher.dense is not None else None,
            "built_at": searcher.cfg.get("built_at"),
            "methods": [m for m in METHODS if m != "dense" or searcher.dense is not None],
            "stats": stats, "fixes": fixes, "eval": _latest_eval(index)}


def create_app(index: str = "default", use_dense: bool = True):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse

    searcher = Searcher(index, use_dense=use_dense)
    ev = _latest_eval(index)
    if ev and ev.get("params"):  # rank with the weights tuned on the dev queries, as in the evaluation
        from .similarity import SimParams

        searcher.params = SimParams(**ev["params"])
    if searcher.dense is not None:
        searcher._dense_scores("warm up")  # load E5 now, so the first query is not slow
    # Loaded once at startup; every request reuses the same searcher and data.
    relevance = load_relevance()
    preferred = demo_order(index)

    app = FastAPI(title="tbsearch", docs_url=None, redoc_url=None)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    def info():
        return info_payload(searcher, index)

    @app.get("/api/examples")
    def examples():
        return examples_payload(searcher, relevance, preferred=preferred)

    @app.post("/api/search")
    def search(q: dict = Body(...)):  # sync handler: FastAPI runs it in a worker thread
        text, k, exclude_id = q.get("text"), q.get("k", 10), q.get("exclude_id")
        # Validated by hand, because the body arrives as a plain dict.
        if not isinstance(text, str) or not isinstance(k, int) or not isinstance(exclude_id, (str, type(None))):
            raise HTTPException(422, "expected {text: str, k: int, exclude_id: str | null}")
        return search_payload(searcher, text, k, exclude_id, relevance)

    return app


def cmd_serve(args) -> None:
    import uvicorn

    app = create_app(args.index, use_dense=not args.no_dense)
    print(f"tbsearch demo: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
