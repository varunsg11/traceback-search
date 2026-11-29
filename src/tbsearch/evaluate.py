"""Duplicate-pair evaluation.

Each query is an issue that a maintainer marked "Duplicate of #N". By default the query text is
only the duplicate's traceback (what a user would paste); --mode issue uses its title + body.
Relevant = the original #N plus every other issue marked as a duplicate of #N (the same bug),
minus the query itself, which is also removed from the index for that query.

Leakage controls (both on by default, following the instructor's proposal feedback):
- Split by duplicate family. A family is a connected group of issues linked by duplicate marks
  (an original, its duplicates, duplicates of those). Families are ordered by their first query's
  creation time; the oldest families, about --dev-frac of the queries, form the dev split (used to
  tune the traceback-similarity weights and, with --ltr, to train LambdaMART); the rest are test.
  A family never has queries in both splits. --split query restores the old per-query time split.
- Time-restricted candidates. For a query filed at time t, only issues created before t can be
  retrieved, and only those count as relevant. --candidates all restores the old setting, in which
  only the query issue itself is hidden.
Not controlled: BM25 and frame IDF statistics are computed over the whole corpus, later issues
included (the index is built once, not once per query).
Writes runs/<name>/metrics.json, per_query.jsonl and report.md.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import itertools
import json
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config, tbparse
from .corpus import read_jsonl
from .metrics import paired_wilcoxon, per_query, summarize
from .rank import Searcher
from .similarity import SimParams

# Every method is compared with keyword BM25 on the raw text.
BASELINE = "bm25_raw"
# Each ablation is also tested against the full method it removes a part from.
PARENT = {"tbsim_nonorm": "tbsim", "tbsim_uniform": "tbsim", "tbsim_set": "tbsim",
          "rrf_no_tbsim": "rrf", "rrf_no_dense": "rrf"}
# Tuning grid: 3 x 3 = 9 settings, each a full pass over the dev queries.
GRID = {"alpha": [0.5, 1.0, 2.0], "w_frames": [0.4, 0.6, 0.8]}


def families(pairs: list[dict]) -> dict[str, str]:
    """issue id -> family id, where a family is a connected component of the duplicate graph.

    Union-find: an issue that is a duplicate in one pair and an original in another joins both
    groups, so a family can be wider than "one original and its duplicates"."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    for p in pairs:
        a, b = find(p["query"]), find(p["original"])
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {x: find(x) for x in list(parent)}


def split_queries(queries: list[dict], dev_frac: float, by: str = "family") -> tuple[list, list, dict]:
    """(dev, test, stats). Queries must be sorted by creation time.

    by="query": the oldest dev_frac of the queries are dev. by="family": whole families are
    assigned, oldest first (by their first query), until dev holds about dev_frac of the queries."""
    n_dev = int(len(queries) * dev_frac)
    if by == "query":
        dev, test = queries[:n_dev], queries[n_dev:]
    else:
        groups: dict[str, list[dict]] = defaultdict(list)
        for q in queries:
            groups[q["family"]].append(q)
        dev, test = [], []
        for fam in sorted(groups.values(), key=lambda g: g[0]["created_at"]):
            (dev if len(dev) < n_dev else test).extend(fam)
        dev.sort(key=lambda q: q["created_at"])
        test.sort(key=lambda q: q["created_at"])
    dev_fams = {q["family"] for q in dev}
    test_fams = {q["family"] for q in test}
    stats = {"split": by, "families": len(dev_fams | test_fams),
             "families_in_both_splits": len(dev_fams & test_fams),
             "test_queries_with_family_in_dev": sum(q["family"] in dev_fams for q in test)}
    return dev, test, stats


def load_queries(processed: Path = config.PROCESSED, labels: str = "all") -> list[dict]:
    """labels="strict" keeps only GitHub's exact "Duplicate of #N" marks (see corpus.py)."""
    pairs = [p for p in read_jsonl(processed / "duplicates.jsonl")
             if labels == "all" or p.get("source", "strict") == "strict"]
    # Group issues by original: an original and all of its duplicates describe the same bug.
    cluster = defaultdict(set)
    for p in pairs:
        cluster[p["original"]].update([p["original"], p["query"]])
    family = families(pairs)
    queries = {}
    for p in pairs:
        q = queries.setdefault(p["query"], {"query": p["query"], "created_at": p["query_created_at"],
                                            "relevant": set(), "originals": set(),
                                            "family": family[p["query"]]})
        # Relevant = the query's cluster minus the query, so other duplicates of the original count too.
        q["relevant"] |= cluster[p["original"]] - {p["query"]}
        q["originals"].add(p["original"])
    return sorted(queries.values(), key=lambda q: q["created_at"])


# What gets sent to the searcher for one query issue, depending on --mode.
def query_text(row: dict, mode: str) -> str:
    if mode == "issue":
        return f"{row['title']}\n{row['body']}"
    # Default mode: only the parsed tracebacks, without the reporter's prose.
    return "\n\n".join(s["raw"] for s in row["segments"])


def _run_queries(searcher: Searcher, queries: list[dict], docs: dict, mode: str, ablations: bool,
                 desc: str, candidates: str = "before") -> list[dict]:
    out = []
    for q in tqdm(queries, desc=desc, unit="query"):
        row = docs[q["query"]]
        qi = searcher.pos.get(q["query"])
        # Hide the query issue from the index for this query, or it would simply find itself.
        exclude = {qi} if qi is not None else set()
        if candidates == "before":
            # Also hide every issue created at or after the query: the reporter could not have
            # found them. The query has the same timestamp as itself, so it is hidden too.
            exclude = np.flatnonzero(searcher.created >= q["created_at"])
        text = query_text(row, mode)
        # Reuse the segments parsed at build time instead of parsing the query text again.
        qsegs = [tbparse.Segment.from_dict(s) for s in row["segments"]]
        tbparse.normalize(qsegs, searcher.known)
        ids, details = searcher.rankings(text, exclude=exclude, ablations=ablations, qsegs=qsegs)
        relevant = {searcher.pos[r] for r in q["relevant"] if r in searcher.pos}
        if candidates == "before":
            # A duplicate filed after the query cannot be found, so it does not count as relevant.
            relevant = {d for d in relevant if searcher.created[d] < q["created_at"]}
        out.append({"query": q["query"], "relevant": relevant, "ids": ids, "details": details})
    return out


# Per-query metrics for one method; a method that returned nothing for a query scores 0 there.
def _score(results: list[dict], method: str) -> list[dict]:
    return [per_query(r["ids"].get(method, []), r["relevant"]) for r in results]


def tune(searcher: Searcher, dev: list[dict], docs: dict, mode: str,
         candidates: str = "before") -> tuple[SimParams, list]:
    """Grid-search the traceback-similarity weights on the dev split (MRR of the tbsim ranking)."""
    log = []
    best, best_mrr = searcher.params, -1.0
    for alpha, wf in itertools.product(GRID["alpha"], GRID["w_frames"]):
        # Only dev queries are used here, so the test split stays untouched. The weight not given to
        # frames is split equally between exception type and message.
        p = replace(searcher.params, alpha=alpha, w_frames=wf, w_type=(1 - wf) / 2,
                    w_message=(1 - wf) / 2)
        searcher.params = p
        res = _run_queries(searcher, dev, docs, mode, False, f"tune a={alpha} wf={wf}", candidates)
        mrr = summarize(_score(res, "tbsim")).get("MRR", 0.0)
        log.append({"alpha": alpha, "w_frames": wf, "dev_MRR_tbsim": mrr})
        if mrr > best_mrr:
            best, best_mrr = p, mrr
    searcher.params = best
    return best, log


def github_search_ranking(gh, row: dict, pos: dict, k: int, min_interval: float) -> list[int]:
    """GitHub issue search inside the query's repo with the last exception line as a phrase."""
    seg = row["segments"][-1]
    line = f"{seg['exc_type']}: {seg['message']}" if seg["message"] else seg["exc_type"]
    line = line.replace('"', " ")[:120]
    q = f'repo:{row["repo"]} is:issue "{line}"'
    # Wait before each call to stay under the search API's per-minute limit.
    time.sleep(min_interval)
    resp = gh.get("/search/issues", {"q": q, "per_page": k})
    if resp.status_code != 200:
        return []
    ids = [f"{row['repo']}#{it['number']}" for it in resp.json().get("items", [])]
    return [pos[i] for i in ids if i in pos and i != row["id"]]


# Seven features per (query, candidate): the three first-stage scores, tbsim and its three parts.
# A ranker that did not return the candidate contributes 0.
def _ltr_features(r: dict, d: int) -> list[float]:
    det = r["details"].get(d, {})
    comp = det.get("tb_components", {})
    return [det.get("bm25_raw", 0.0), det.get("bm25_tb", 0.0), det.get("dense", 0.0),
            det.get("tbsim", 0.0), comp.get("frames", 0.0), comp.get("type", 0.0),
            comp.get("message", 0.0)]


def load_lightgbm():
    """The lightgbm module, or None when it is missing or cannot load.

    On macOS, `import lightgbm` raises OSError (not ImportError) when the OpenMP runtime
    libomp is not installed (fix: `brew install libomp`).
    """
    try:
        import lightgbm
    except (ImportError, OSError) as e:
        print(f"LTR skipped: lightgbm cannot be loaded ({type(e).__name__}: {str(e).splitlines()[0]})")
        return None
    return lightgbm


def ltr(dev_res: list[dict], test_res: list[dict]) -> None:
    """Train LambdaMART (LightGBM lambdarank) on dev candidates and add an 'ltr' ranking to test."""
    lgb = load_lightgbm()
    # Without LightGBM the run goes on with every other method; the report just has no ltr row.
    if lgb is None:
        return

    X, y, groups = [], [], []
    for r in dev_res:
        cands = list(r["details"])
        # A query with no relevant candidate gives LambdaMART nothing to learn from.
        if not any(c in r["relevant"] for c in cands):
            continue
        X += [_ltr_features(r, c) for c in cands]
        y += [int(c in r["relevant"]) for c in cands]
        groups.append(len(cands))
    if not groups:
        print("LTR skipped: no dev query has a relevant candidate")
        return
    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05,
                           num_leaves=15, min_child_samples=5, verbose=-1)
    model.fit(np.array(X), np.array(y), group=groups)
    for r in test_res:
        cands = list(r["details"])
        if not cands:
            r["ids"]["ltr"] = []
            continue
        s = model.predict(np.array([_ltr_features(r, c) for c in cands]))
        r["ids"]["ltr"] = [cands[i] for i in np.argsort(-s, kind="stable")]


def run(index: str = "default", mode: str = "traceback", dev_frac: float = 0.3,
        limit: int | None = None, no_tune: bool = False, use_ltr: bool = False,
        github: bool = False, use_dense: bool = True, name: str | None = None,
        labels: str = "all", split: str = "family", candidates: str = "before") -> dict:
    """Run the full evaluation (tune on dev, score on test) and write it to runs/<name>/."""
    searcher = Searcher(index, use_dense=use_dense)
    docs = {r["id"]: r for r in read_jsonl(config.PROCESSED / "issues.jsonl")}
    queries = [q for q in load_queries(labels=labels) if q["query"] in docs]
    if limit:
        queries = queries[:limit]
    # Queries are sorted by creation time; older families become dev, newer ones test.
    dev, test, split_stats = split_queries(queries, dev_frac, split)
    # For the report: how much a plain per-query split would have leaked.
    _, _, query_split_stats = split_queries(queries, dev_frac, "query")
    print(f"{len(queries)} queries: {len(dev)} dev / {len(test)} test (time split by {split}); "
          f"{split_stats['families']} families, {split_stats['families_in_both_splits']} in both splits "
          f"(per-query split: {query_split_stats['families_in_both_splits']}); candidates: {candidates}")
    if not test:
        raise SystemExit("no test queries; crawl more data first")

    tuning = []
    if dev and not no_tune:
        _, tuning = tune(searcher, dev, docs, mode, candidates)
    print(f"traceback similarity params: {asdict(searcher.params)}")

    test_res = _run_queries(searcher, test, docs, mode, True, "test", candidates)
    if use_ltr and dev:
        dev_res = _run_queries(searcher, dev, docs, mode, False, "dev (ltr)", candidates)
        ltr(dev_res, test_res)
    if github:
        from .github import GitHub

        token = config.load_token()
        gh = GitHub(token)
        interval = 2.1 if token else 6.1  # search API: 30 / 10 requests per minute
        for r in tqdm(test_res, desc="github search", unit="query"):
            r["ids"]["github_search"] = github_search_ranking(gh, docs[r["query"]], searcher.pos, 10,
                                                              interval)

    # Score every method on the test split. p-values come from a paired Wilcoxon test on the
    # per-query reciprocal ranks against bm25_raw.
    methods = sorted({m for r in test_res for m in r["ids"]})
    per_method = {m: _score(test_res, m) for m in methods}
    base_rr = [x["rr"] for x in per_method.get(BASELINE, [])]
    metrics = {}
    for m in methods:
        s = summarize(per_method[m])
        if m != BASELINE and base_rr:
            s["p_vs_bm25_raw"] = paired_wilcoxon([x["rr"] for x in per_method[m]], base_rr)
        if PARENT.get(m) in per_method:
            s["p_vs_parent"] = paired_wilcoxon([x["rr"] for x in per_method[m]],
                                               [x["rr"] for x in per_method[PARENT[m]]])
        metrics[m] = s

    # Outputs: metrics.json (summary), per_query.jsonl (one row per test query), report.md (table).
    out = config.RUNS / (name or time.strftime("eval_%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    summary = {"index": index, "mode": mode, "labels": labels, "n_dev": len(dev), "n_test": len(test),
               "split": split_stats, "per_query_split_would_leak": query_split_stats,
               "candidates": candidates,
               "test_queries_without_relevant": sum(not r["relevant"] for r in test_res),
               "params": asdict(searcher.params), "tuning": tuning, "metrics": metrics,
               "cross_repo_queries": sum(any(o.split("#")[0] != q["query"].split("#")[0]
                                             for o in q["originals"]) for q in test)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(out / "per_query.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(test_res):
            row = {"query": r["query"], "relevant": [searcher.meta[d]["id"] for d in r["relevant"]]}
            row |= {m: per_method[m][i] for m in methods}
            row["top5_rrf"] = [searcher.meta[d]["id"] for d in r["ids"].get("rrf", [])[:5]]
            f.write(json.dumps(row) + "\n")
    report = render_report(summary)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {out}")
    return summary


def render_report(summary: dict) -> str:
    lines = [f"Test queries: {summary['n_test']} (dev: {summary['n_dev']}), query mode: {summary['mode']}"]
    if "split" in summary:
        sp = summary["split"]
        lines.append(f"Split by {sp['split']}: {sp['families']} duplicate families, "
                     f"{sp['families_in_both_splits']} in both splits; candidates: {summary['candidates']}")
    lines += ["", "| Method | MRR | R@1 | R@10 | nDCG@10 | p vs bm25_raw | p vs full method |",
              "|---|---|---|---|---|---|---|"]
    # Rows sorted by MRR, best first.
    for m, s in sorted(summary["metrics"].items(), key=lambda kv: -kv[1].get("MRR", 0)):
        p = s.get("p_vs_bm25_raw")
        p_str = "" if m == BASELINE else ("tied" if p is None else f"{p:.3g}")
        pp = s.get("p_vs_parent")
        pp_str = f"{pp:.3g} (vs {PARENT[m]})" if pp is not None else ("tied" if m in PARENT else "")
        lines.append(f"| {m} | {s['MRR']:.3f} | {s['R@1']:.3f} | {s['R@10']:.3f} | {s['nDCG@10']:.3f} | {p_str} "
                     f"| {pp_str} |")
    return "\n".join(lines)


def main(args) -> None:
    run(args.index, args.mode, args.dev_frac, args.limit, args.no_tune, args.ltr, args.github,
        not args.no_dense, args.name, args.labels, args.split, args.candidates)


def add_arguments(p) -> None:
    p.add_argument("--index", default="default", help="index folder name under indexes/")
    p.add_argument("--mode", choices=["traceback", "issue"], default="traceback",
                   help="traceback: query with the parsed traceback only; issue: title + body")
    p.add_argument("--dev-frac", type=float, default=0.3,
                   help="share of the queries (oldest families first) used as the dev split")
    p.add_argument("--limit", type=int, default=None, help="use only the first N queries (by time)")
    p.add_argument("--no-tune", action="store_true", help="keep the default similarity weights")
    p.add_argument("--ltr", action="store_true", help="train LambdaMART on dev, evaluate on test")
    p.add_argument("--github", action="store_true", help="add the GitHub issue-search baseline (slow)")
    p.add_argument("--no-dense", action="store_true", help="ignore dense embeddings")
    p.add_argument("--name", default=None, help="run folder name under runs/")
    p.add_argument("--labels", choices=["all", "strict"], default="all",
                   help='strict: only exact "Duplicate of #N" marks, without closing comments')
    p.add_argument("--split", choices=["family", "query"], default="family",
                   help="family: keep each duplicate family in one split (default); query: old per-query split")
    p.add_argument("--candidates", choices=["before", "all"], default="before",
                   help="before: only issues created before the query can be retrieved (default); "
                        "all: every issue except the query")
