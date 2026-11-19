"""Turn the raw crawl into the searchable corpus and the duplicate test set.

Writes to data/processed/:
  issues.jsonl      one row per issue (pull requests excluded): text, metadata, parsed tracebacks
  duplicates.jsonl  duplicate -> original pairs from maintainers' "Duplicate of #N" comments
                    (source="strict") and closing comments like "closing as duplicate of #N"
                    (source="closing")
  stats.json        per-repo counts (issues, issues with a traceback, duplicate pairs kept / dropped)

Only the title and body of an issue are indexed later. Comments are used for labels only, so
an original's later comments (which often quote the duplicate's traceback) cannot leak.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from . import config, tbparse

# GitHub marks an issue as a duplicate when someone with write access comments
# "Duplicate of #N" (also owner/repo#N or a full issue URL).
DUPLICATE = re.compile(
    r"^\s*duplicate\s+of\s+(?:(?P<repo>[\w.-]+/[\w.-]+)?#(?P<num>\d+)"
    r"|https://github\.com/(?P<urepo>[\w.-]+/[\w.-]+)/issues/(?P<unum>\d+))",
    re.I,
)
# Maintainers also close duplicates in prose ("Closing as a duplicate of #N", "This is a duplicate
# of https://github.com/o/r/issues/N, so closing"). On our Nov 12 crawl these outnumber the exact
# "Duplicate of #N" form. We accept them only from write-access users, only on issues that ended up
# closed, and only when the sentence is not hedged ("might be", "possible duplicate?", ...).
# Pairs carry source="strict" or source="closing" so the evaluation can report both.
CLOSING_DUPLICATE = re.compile(
    r"\bduplicate[sd]?\s+(?:of|to)\s+(?:issue\s+)?"
    r"(?:(?P<repo>[\w.-]+/[\w.-]+)?#(?P<num>\d+)"
    r"|https://github\.com/(?P<urepo>[\w.-]+/[\w.-]+)/issues/(?P<unum>\d+))",
    re.I,
)
HEDGE = re.compile(r"\?|\b(?:might|may|maybe|possibl[ey]|perhaps|probably|not an? dup\w*|isn't|is not"
                   r"|i think|could be|seems)\b", re.I)
# author_association values of users with write access (the people who can mark duplicates).
WRITE_ACCESS = {"OWNER", "MEMBER", "COLLABORATOR"}
# A top-level name must appear in site-packages frames at least this often to count as a known
# package, which filters out rare names.
MIN_PACKAGE_COUNT = 3
# Repos whose import name differs from the repo name (used to seed known packages).
IMPORT_NAMES = {
    "scikit-learn": ["sklearn"], "pillow": ["PIL"], "pyyaml": ["yaml"], "redis-py": ["redis"],
    "plotly.py": ["plotly"], "openai-python": ["openai"], "jinja": ["jinja2"],
    "pytorch-lightning": ["lightning", "pytorch_lightning"], "vision": ["torchvision"],
    "pytest": ["pytest", "_pytest"], "ipython": ["IPython"], "spacy": ["spacy"],
    "python-dotenv": ["dotenv"], "mongo-python-driver": ["pymongo"], "boto3": ["boto3", "botocore"],
    "pydantic": ["pydantic", "pydantic_core"], "langchain": ["langchain", "langchain_core"],
}


def import_names(repo: str) -> list[str]:
    # Default guess: the repo name, lowercased, with '-' and '.' replaced by '_'. IMPORT_NAMES lists
    # the repos where that guess is wrong.
    name = repo.split("/", 1)[1].lower()
    return IMPORT_NAMES.get(name, [name.replace("-", "_").replace(".", "_")])


def read_jsonl(path: Path) -> Iterator[dict]:
    # A missing file yields no rows (for example an endpoint that was not crawled).
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def parse_duplicate(body: str, repo: str) -> str | None:
    # match(), not search(): GitHub records the mark only when the comment starts with "Duplicate of".
    # Same-repo references (#N) get the current repo prefixed, so ids are always "owner/repo#N".
    m = DUPLICATE.match(body or "")
    if not m:
        return None
    if m["num"]:
        return f"{m['repo'] or repo}#{m['num']}"
    return f"{m['urepo']}#{m['unum']}"


def parse_closing_duplicate(body: str, repo: str) -> str | None:
    """A non-hedged "... duplicate of #N" anywhere in the comment (see CLOSING_DUPLICATE)."""
    m = CLOSING_DUPLICATE.search(body or "")
    # Look for hedging words in the 80 characters before the mark and just after it.
    if not m or HEDGE.search(body[max(0, m.start() - 80):m.end() + 5]):
        return None
    if m["num"]:
        return f"{m['repo'] or repo}#{m['num']}"
    return f"{m['urepo']}#{m['unum']}"


def raw_repo_dirs(repos: list[str] | None) -> list[Path]:
    # Without --repo, every crawled folder under data/raw/ is used.
    if repos:
        return [config.RAW / config.repo_dirname(r) for r in repos]
    return sorted(p for p in config.RAW.glob("*__*") if p.is_dir())


def build(repos: list[str] | None = None, out: Path = config.PROCESSED) -> dict:
    # Issue ids are "owner/repo#number" everywhere in the pipeline.
    issues: dict[str, dict] = {}
    comments_by_repo: dict[str, list[dict]] = {}
    for d in raw_repo_dirs(repos):
        repo = config.dirname_repo(d.name)
        for row in read_jsonl(d / "issues.jsonl"):
            if row.get("is_pr"):
                continue
            issues[f"{repo}#{row['number']}"] = {"repo": repo, **row}  # later rows win (re-crawls)
        comments_by_repo[repo] = list(read_jsonl(d / "comments.jsonl"))

    # Pass 1: parse every traceback and learn which top-level packages appear in site-packages.
    segments: dict[str, list[tbparse.Segment]] = {}
    pkg_counts: Counter = Counter()
    for iid, row in tqdm(issues.items(), desc="parse", unit="issue"):
        segs = tbparse.extract(f"{row['title']}\n{row['body']}")
        if segs:
            segments[iid] = segs
            pkg_counts.update(tbparse.top_level_packages(segs))
    known = frozenset({p for p, c in pkg_counts.items() if c >= MIN_PACKAGE_COUNT}
                      | {n for repo in comments_by_repo for n in import_names(repo)})
    # Pass 2: normalize frames, now that source-checkout paths can be mapped to known packages.
    for segs in segments.values():
        tbparse.normalize(segs, known)

    def issue_rows():
        for iid, row in issues.items():
            yield {
                "id": iid, "repo": row["repo"], "number": row["number"], "title": row["title"],
                "body": row["body"], "state": row["state"], "state_reason": row.get("state_reason"),
                "created_at": row["created_at"], "closed_at": row.get("closed_at"),
                "url": row["url"], "labels": row.get("labels", []),
                "segments": [s.to_dict() for s in segments.get(iid, [])],
            }

    n_issues = write_jsonl(out / "issues.jsonl", issue_rows())

    # Duplicate pairs.
    stats = defaultdict(Counter)
    for iid, row in issues.items():
        stats[row["repo"]]["issues"] += 1
        stats[row["repo"]]["with_traceback"] += iid in segments
    pairs = []
    # Each mark is either kept or counted under the first drop reason that applies, so stats.json
    # shows where the labels went.
    for repo, comments in comments_by_repo.items():
        for c in comments:
            if c.get("author_association") not in WRITE_ACCESS:
                continue
            target, source = parse_duplicate(c["body"], repo), "strict"
            if not target:
                target, source = parse_closing_duplicate(c["body"], repo), "closing"
            if not target:
                continue
            query = f"{repo}#{c['issue_number']}"
            st = stats[repo]
            st["duplicate_marks" if source == "strict" else "closing_marks"] += 1
            if query not in issues:
                st["dropped_query_not_issue"] += 1  # e.g. the comment was on a pull request
            elif source == "closing" and issues[query]["state"] != "closed":
                st["dropped_closing_still_open"] += 1
            elif target not in issues:
                st["dropped_original_not_crawled"] += 1
            elif target == query:
                st["dropped_self"] += 1
            elif query not in segments:
                st["dropped_no_traceback"] += 1
            # The original must be older than the duplicate: a real user could only have found an issue that
            # already existed.
            elif issues[target]["created_at"] >= issues[query]["created_at"]:
                st["dropped_original_newer"] += 1
            else:
                st["pairs_kept"] += 1
                pairs.append({"query": query, "original": target, "marked_at": c["created_at"],
                              "query_created_at": issues[query]["created_at"],
                              "cross_repo": target.split("#")[0] != repo, "source": source})
    # One row per (query, original); a strict mark wins over a closing comment for the same pair.
    pairs.sort(key=lambda p: p["source"] == "strict")  # strict rows last, so the dict keeps them
    pairs = list({(p["query"], p["original"]): p for p in pairs}.values())
    pairs.sort(key=lambda p: p["query_created_at"])
    write_jsonl(out / "duplicates.jsonl", pairs)
    summary = {
        "issues": n_issues,
        "issues_with_traceback": len(segments),
        "duplicate_pairs": len(pairs),
        "duplicate_pairs_by_source": dict(Counter(p["source"] for p in pairs)),
        "known_packages": len(known),
        "per_repo": {r: dict(c) for r, c in sorted(stats.items())},
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # index.py saves this list with the index so query tracebacks are normalized the same way.
    (out / "known_packages.json").write_text(json.dumps(sorted(known)), encoding="utf-8")
    return summary


def main(args) -> None:
    summary = build(args.repo)
    print(f"issues: {summary['issues']}  with traceback: {summary['issues_with_traceback']}  "
          f"duplicate pairs: {summary['duplicate_pairs']}")
    print(f"details in {config.PROCESSED / 'stats.json'}")


def add_arguments(p) -> None:
    p.add_argument("--repo", action="append", help="only these owner/repo folders (default: all crawled)")
