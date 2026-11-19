"""Link an issue to the pull request that fixed it and the first release containing the fix.

1. Merged pull requests that say "fixes #N" / "closes #N" / "resolves #N" (GitHub's closing
   keywords, also owner/repo#N and full issue URLs) are linked to issue N.
2. For each linked PR we take its merge commit and ask a local treeless clone
   (git clone --filter=tree:0) for every tag that contains it: `git tag --contains <sha>`.
   The fixed-in release is the lowest final version among those tags (pre-releases only if
   nothing else contains it). This costs no API calls.
Issues without a linked PR get fixed_in = None ("unknown"); we never guess.
Caveat: projects that backport fixes to release branches may ship a fix earlier than the first
tag on the main line; we report the first tag that contains the main-line commit.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

from packaging.version import InvalidVersion, Version
from tqdm import tqdm

from . import config
from .corpus import read_jsonl, write_jsonl

# GitHub's closing keywords (close/closes/closed, fix/fixes/fixed, resolve/resolves/resolved)
# followed by #N, owner/repo#N or a full issue URL.
CLOSING = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b:?\s+"
    r"(?:(?P<repo>[\w.-]+/[\w.-]+)?#(?P<num>\d+)"
    r"|https://github\.com/(?P<urepo>[\w.-]+/[\w.-]+)/issues/(?P<unum>\d+))",
    re.I,
)
# The version number at the end of a tag name: "v2.1.0" -> "2.1.0", "3.1.0rc0" -> "3.1.0rc0".
TAG_VERSION = re.compile(r"(\d+(?:\.\d+){1,3}(?:(?:a|b|rc)\d+)?(?:\.post\d+)?)$")


def closing_references(text: str, repo: str) -> list[str]:
    out = []
    for m in CLOSING.finditer(text or ""):
        if m["num"]:
            out.append(f"{m['repo'] or repo}#{m['num']}")
        else:
            out.append(f"{m['urepo']}#{m['unum']}")
    # dict.fromkeys removes repeats but keeps the order of first mention.
    return list(dict.fromkeys(out))


def link_pull_requests(repos: list[str] | None = None) -> dict[str, list[dict]]:
    """issue id -> merged PRs that close it."""
    from .corpus import raw_repo_dirs

    links: dict[str, list[dict]] = defaultdict(list)
    for d in raw_repo_dirs(repos):
        repo = config.dirname_repo(d.name)
        for pr in read_jsonl(d / "pulls.jsonl"):
            # Only merged PRs can have fixed anything.
            if not pr.get("merged_at"):
                continue
            for issue in closing_references(f"{pr['title']}\n{pr['body']}", repo):
                links[issue].append({"repo": repo, "pr": pr["number"], "url": pr["url"],
                                     "sha": pr.get("merge_commit_sha"), "merged_at": pr["merged_at"],
                                     "base_ref": pr.get("base_ref")})
    return links


# Runs one git command and captures its output; callers check returncode themselves.
def _git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def ensure_clone(repo: str, update: bool = False) -> Path | None:
    dest = config.CLONES / config.repo_dirname(repo)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # --filter=tree:0 downloads commits and tags but no file trees, which is all `git tag --contains`
        # needs; --no-checkout skips writing the files to disk.
        r = _git(["clone", "--filter=tree:0", "--no-checkout", "--quiet",
                  f"https://github.com/{repo}.git", str(dest)])
        if r.returncode != 0:
            print(f"[fixlink] clone of {repo} failed: {r.stderr.strip()[:200]}")
            return None
    elif update:
        _git(["fetch", "--tags", "--quiet"], cwd=dest)
    return dest


def tag_versions(clone: Path) -> dict[str, Version]:
    out = {}
    # Map each tag to a parsed Version; tags without a version number are ignored.
    for tag in _git(["tag", "-l"], cwd=clone).stdout.split():
        m = TAG_VERSION.search(tag)
        if not m:
            continue
        try:
            out[tag] = Version(m[1])
        except InvalidVersion:
            continue
    return out


def first_release_containing(clone: Path, sha: str, versions: dict[str, Version]) -> tuple[str | None, bool]:
    """(lowest release tag containing sha, whether git knows the commit at all)."""
    r = _git(["tag", "--contains", sha], cwd=clone)
    # git fails when the clone does not contain this commit.
    if r.returncode != 0:
        return None, False
    found = [versions[t] for t in r.stdout.split() if t in versions]
    # Prefer final releases; fall back to pre-releases (e.g. 3.1.0rc0) only when no final release
    # contains the commit yet.
    final = [v for v in found if not v.is_prerelease and not v.is_devrelease]
    pool = final or found
    return (str(min(pool)) if pool else None), True


def build_fixes(repos: list[str] | None = None, clone: bool = True, update: bool = False,
                only: set[str] | None = None, out: Path = config.PROCESSED / "fixes.jsonl") -> int:
    links = link_pull_requests(repos)
    issue_ids = set(links) if only is None else set(links) & only
    by_repo = defaultdict(list)
    for iid in issue_ids:
        by_repo[iid.split("#")[0]].append(iid)
    rows = []
    for repo, ids in sorted(by_repo.items()):
        clone_dir = ensure_clone(repo, update) if clone else None
        versions = tag_versions(clone_dir) if clone_dir else {}
        for iid in tqdm(ids, desc=f"fixlink {repo}", unit="issue", leave=False):
            # Several PRs can close one issue; the one in the earliest release wins.
            prs = sorted(links[iid], key=lambda p: p["merged_at"])
            best_version, best_pr, seen_commit = None, None, False
            if clone_dir:
                for pr in prs:
                    # A PR from another repo is not in this clone, so its release cannot be looked up here.
                    if pr["repo"] != repo or not pr["sha"]:
                        continue
                    v, known_commit = first_release_containing(clone_dir, pr["sha"], versions)
                    seen_commit |= known_commit
                    if v and (best_version is None or Version(v) < Version(best_version)):
                        best_version, best_pr = v, pr["url"]
            # released: a tag contains the fix; unreleased: merged but in no tag yet;
            # unknown: no clone, no merge commit, or git does not know the commit.
            status = "released" if best_version else ("unreleased" if seen_commit else "unknown")
            rows.append({"issue": iid, "prs": prs, "fixed_in": best_version, "status": status,
                         "fix_pr": best_pr or prs[0]["url"]})
    return write_jsonl(out, rows)


# issue id -> its row in fixes.jsonl (empty if fixlink has not been run).
def load_fixes(path: Path = config.PROCESSED / "fixes.jsonl") -> dict[str, dict]:
    return {r["issue"]: r for r in read_jsonl(path)}


def main(args) -> None:
    # Looking up releases for every linked issue is slow, so these flags narrow the set of issues.
    only = None
    if args.duplicates_only or args.with_traceback:
        only = set()
        for p in read_jsonl(config.PROCESSED / "duplicates.jsonl"):
            only.add(p["original"])
    if args.with_traceback:  # the issues the demo can return for a pasted traceback
        only |= {r["id"] for r in read_jsonl(config.PROCESSED / "issues.jsonl") if r["segments"]}
    n = build_fixes(args.repo, clone=not args.no_clone, update=args.update, only=only)
    print(f"wrote {n} issue -> fix links to {config.PROCESSED / 'fixes.jsonl'}")


def add_arguments(p) -> None:
    p.add_argument("--repo", action="append", help="only these owner/repo folders")
    p.add_argument("--no-clone", action="store_true", help="link PRs only, skip fixed-in releases")
    p.add_argument("--update", action="store_true", help="fetch new tags into existing clones")
    p.add_argument("--duplicates-only", action="store_true",
                   help="only resolve originals in the duplicate test set (faster)")
    p.add_argument("--with-traceback", action="store_true",
                   help="resolve the test set's originals plus every issue that has a traceback")
