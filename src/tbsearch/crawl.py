"""Crawl issues, comments and merged pull requests from GitHub.

For each repository in configs/repos.txt this writes JSON lines to data/raw/<owner>__<repo>/:
  issues.jsonl    every issue and pull request (the issues endpoint returns both; is_pr marks PRs)
  comments.jsonl  comments that mention "duplicate" (pass --keep-all-comments to keep every comment)
  pulls.jsonl     merged pull requests with their merge commit, used by fixlink
and keeps a state.json so an interrupted crawl resumes where it stopped.

Authenticated requests are limited to 5,000 per hour (60 without a token). Repo-level endpoints
return 100 items per request, so a big repo costs a few thousand requests in total.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from . import config
from .github import GitHub

ENDPOINTS = ("issues", "comments", "pulls")


def _slim_issue(it: dict) -> dict:
    pr = it.get("pull_request")
    return {
        "number": it["number"],
        "title": it.get("title") or "",
        "body": it.get("body") or "",
        "state": it.get("state"),
        "state_reason": it.get("state_reason"),
        "created_at": it.get("created_at"),
        "closed_at": it.get("closed_at"),
        "url": it.get("html_url"),
        "user": (it.get("user") or {}).get("login"),
        "author_association": it.get("author_association"),
        "labels": [lab.get("name") for lab in it.get("labels") or [] if isinstance(lab, dict)],
        "n_comments": it.get("comments", 0),
        "is_pr": pr is not None,
        "merged_at": (pr or {}).get("merged_at"),
    }


def _slim_comment(c: dict) -> dict:
    return {
        "id": c["id"],
        "issue_number": int(c["issue_url"].rstrip("/").rsplit("/", 1)[1]),
        "body": c.get("body") or "",
        "created_at": c.get("created_at"),
        "user": (c.get("user") or {}).get("login"),
        "author_association": c.get("author_association"),
    }


def _slim_pull(p: dict) -> dict:
    return {
        "number": p["number"],
        "title": p.get("title") or "",
        "body": p.get("body") or "",
        "merged_at": p.get("merged_at"),
        "merge_commit_sha": p.get("merge_commit_sha"),
        "base_ref": (p.get("base") or {}).get("ref"),
        "url": p.get("html_url"),
    }


def crawl_repo(
    gh: GitHub,
    repo: str,
    endpoints=ENDPOINTS,
    max_pages: int | None = None,
    newest_first: bool = False,
    keep_all_comments: bool = False,
) -> dict:
    out = config.RAW / config.repo_dirname(repo)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    direction = "desc" if newest_first else "asc"
    counts = {}

    specs = {
        "issues": (f"/repos/{repo}/issues", {"state": "all", "sort": "created"}, _slim_issue, None),
        "comments": (f"/repos/{repo}/issues/comments", {"sort": "created"}, _slim_comment,
                     None if keep_all_comments else (lambda c: "duplicate" in c["body"].lower())),
        "pulls": (f"/repos/{repo}/pulls", {"state": "closed", "sort": "created"}, _slim_pull,
                  lambda p: p["merged_at"] is not None),
    }
    for name in endpoints:
        path, params, slim, keep = specs[name]
        key = f"{name}:{direction}"
        st = state.get(key, {"next_url": None, "pages": 0, "done": False})
        if st["done"]:
            counts[name] = "done earlier"
            continue
        written = 0
        with open(out / f"{name}.jsonl", "a", encoding="utf-8") as f, tqdm(
            desc=f"{repo} {name}", unit="page", leave=False
        ) as bar:
            for nxt, items in gh.pages(path, {**params, "direction": direction, "per_page": 100},
                                       start_url=st["next_url"], max_pages=max_pages):
                for it in items:
                    row = slim(it)
                    if keep is None or keep(row):
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        written += 1
                f.flush()
                bar.update(1)
                # Saved after every page, so an interrupted crawl resumes from next_url.
                st = {"next_url": nxt, "pages": st["pages"] + 1, "done": nxt is None}
                state[key] = st
                state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        counts[name] = written
    return counts


def main(args) -> None:
    token = config.load_token()
    if not token:
        print("No GITHUB_TOKEN found (.env or environment): limited to 60 requests per hour.")
    gh = GitHub(token)
    repos = args.repo or config.read_repo_list(args.repos)
    endpoints = tuple(args.only.split(",")) if args.only else ENDPOINTS
    for repo in repos:
        counts = crawl_repo(gh, repo, endpoints, args.max_pages, args.newest_first,
                            args.keep_all_comments)
        print(f"{repo}: {counts}  (requests so far: {gh.requests_made})")


def add_arguments(p) -> None:
    p.add_argument("--repos", type=Path, default=None, help="repo list file (default configs/repos.txt)")
    p.add_argument("--repo", action="append", help="crawl only this owner/repo (repeatable)")
    p.add_argument("--only", help="comma-separated subset of: issues,comments,pulls")
    p.add_argument("--max-pages", type=int, default=None,
                   help="stop each endpoint after this many pages (for samples and smoke tests)")
    p.add_argument("--newest-first", action="store_true", help="crawl newest items first (sampling)")
    p.add_argument("--keep-all-comments", action="store_true")
