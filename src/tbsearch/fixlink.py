"""Link an issue to the pull request that fixed it and the first release containing the fix.

1. Merged pull requests that say "fixes #N" / "closes #N" / "resolves #N" (GitHub's closing
   keywords, also owner/repo#N and full issue URLs) are linked to issue N.
2. For each linked PR we take its merge commit and ask a local treeless clone
   (git clone --filter=tree:0) for every tag that contains it: `git tag --contains <sha>`.
   The fixed-in release is the lowest final version among those tags (pre-releases only if
   nothing else contains it). This costs no API calls.
3. Backports. A fix can reach a release branch as a different commit, so a tag on that branch
   does not contain the main-line commit. One `git log --all` pass per clone finds those copies:
   - "Backport PR #N" / "Backport of #N" / branch names like "backport-N" (pandas, numpy);
   - a subject ending in "(#N)", GitHub's squash suffix, which survives a cherry-pick
     (transformers, scikit-learn);
   - "(cherry picked from commit <sha>)" written by `git cherry-pick -x`;
   - GitHub's "Merge pull request #N from ..." subject, for PRs whose merge_commit_sha is only
     GitHub's test merge and sits on no branch (common before about 2014).
   Commits whose subject starts with "Revert" are skipped. fixed_in is the lowest release over the
   main-line commit and its copies; fixed_in_mainline keeps the main-line answer, and via says
   which one won.
4. Merge strategies. GitHub's merge_commit_sha is the merge commit (merge), the single squashed
   commit (squash) or the last rebased commit (rebase). All three sit on the base branch and the
   PR's whole change is reachable from them, so `git tag --contains` is correct for each. We
   still record the strategy (from the commit's parent count and squash suffix) so coverage can
   be reported per strategy. A PR with no usable merge commit (empty, or on no branch) can still be
   resolved through the commits above. A commit the clone has but no branch or tag reaches does
   not count as known, so such a fix is "unknown", not "unreleased".
Issues without a linked PR get fixed_in = None ("unknown"); we never guess.
`fixlink --report` writes coverage numbers; `--sample-check N` writes a CSV for the manual
accuracy check and `--score-check FILE` scores the filled-in CSV.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import csv
import json
import math
import random
import re
import subprocess
from collections import Counter, defaultdict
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
# "Backport PR #52154", "Backport of #24450", "charris/backport-33277" -> the main-line PR number.
BACKPORT_REF = re.compile(r"\bback-?port(?:ed)?(?:[-_ ]+|\s+of\s+|\s+pr\s+)+#?(\d{2,6})\b", re.I)
# GitHub's squash suffix at the end of a subject; a backport of a squash can carry two: "(#1) (#2)".
SQUASH_SUFFIX = re.compile(r"((?:\s*\(#\d+\))+)\s*$")
# GitHub's own merge-commit subject. Old PRs (e.g. pandas 2013) often have a merge_commit_sha that is
# only GitHub's test merge, on no branch; the real merge commit is found through this subject.
MERGE_SUBJECT = re.compile(r"^Merge pull request #(\d+) from ")
CHERRY_PICK = re.compile(r"cherry picked from commit ([0-9a-f]{7,40})")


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


class CommitIndex:
    """What one `git log --all` pass says about a clone: copies of each PR's change and parent counts."""

    def __init__(self, clone: Path):
        self.by_pr: dict[int, set[str]] = defaultdict(set)      # PR number -> commits carrying it
        self.backport_of: dict[int, set[str]] = defaultdict(set)  # PR number -> explicit backports
        self.cherry: dict[str, set[str]] = defaultdict(set)     # source sha prefix -> picked commits
        self.parents: dict[str, int] = {}
        self.subject: dict[str, str] = {}
        # Commits on the default branch (origin/HEAD); anything else that ships a fix is a backport.
        self.mainline = set(_git(["rev-list", "refs/remotes/origin/HEAD"], cwd=clone).stdout.split())
        out = _git(["log", "--all", "--format=%H%x1f%P%x1f%B%x1e"], cwd=clone).stdout
        for rec in out.split("\x1e"):
            parts = rec.strip("\n").split("\x1f")
            if len(parts) != 3:
                continue
            sha, parents, body = parts
            subject = body.split("\n", 1)[0]
            self.parents[sha] = len(parents.split())
            self.subject[sha] = subject
            if subject.lower().startswith("revert"):
                continue
            m = MERGE_SUBJECT.match(subject)
            if m:
                self.by_pr[int(m[1])].add(sha)
            m = SQUASH_SUFFIX.search(subject)
            if m:
                for n in re.findall(r"#(\d+)", m[1]):
                    self.by_pr[int(n)].add(sha)
            for n in BACKPORT_REF.findall(body):
                self.backport_of[int(n)].add(sha)
            for src in CHERRY_PICK.findall(body):
                self.cherry[src[:7]].add(sha)

    def copies(self, pr: int, sha: str | None) -> set[str]:
        """Commits other than the merge commit that carry this PR's change."""
        out = self.by_pr.get(pr, set()) | self.backport_of.get(pr, set())
        if sha:
            out |= self.cherry.get(sha[:7], set())
        return out - {sha}

    def merge_strategy(self, pr: int, sha: str | None) -> str:
        if not sha or sha not in self.parents:
            return "unknown"
        if self.parents[sha] > 1:
            return "merge"
        m = SQUASH_SUFFIX.search(self.subject.get(sha, ""))
        if m and str(pr) in re.findall(r"#(\d+)", m[1]):
            return "squash"
        return "rebase-or-other"


def first_releases(clone: Path, versions: dict[str, Version]) -> dict[str, str]:
    """sha -> lowest final release whose tag contains it (else the lowest pre-release), for every
    tagged commit at once.

    Tags are visited in version order; `git rev-list <tag> ^<every lower tag>` lists exactly the
    commits that first appear in that tag. This is one git call per tag instead of one
    `git tag --contains` per commit, which was over an hour for pandas once backport copies were added."""
    out: dict[str, str] = {}
    for final_only in (True, False):
        tags = sorted((v, t) for t, v in versions.items()
                      if not final_only or not (v.is_prerelease or v.is_devrelease))
        lower: list[str] = []
        for v, t in tags:
            refs = [f"refs/tags/{t}"] + [f"^refs/tags/{x}" for x in lower]
            r = subprocess.run(["git", "rev-list", "--stdin"], cwd=clone, input="\n".join(refs) + "\n",
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            for sha in r.stdout.split():
                # The final-only pass runs first, so a final release always wins over a pre-release.
                out.setdefault(sha, str(v))
            lower.append(t)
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


def _lowest(versions: list[str]) -> str | None:
    return str(min(Version(v) for v in versions)) if versions else None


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
        commits = CommitIndex(clone_dir) if clone_dir else None
        releases = first_releases(clone_dir, versions) if clone_dir else {}

        def release_of(sha: str) -> tuple[str | None, bool]:
            # (lowest release containing sha, whether the clone knows the commit at all)
            return releases.get(sha), sha in commits.parents

        for iid in tqdm(ids, desc=f"fixlink {repo}", unit="issue", leave=False):
            # Several PRs can close one issue; the one in the earliest release wins.
            prs = sorted(links[iid], key=lambda p: p["merged_at"])
            best_version, best_pr, seen_commit = None, None, False
            mainline, via, strategy, n_copies = [], None, "unknown", 0
            if commits is not None:
                for pr in prs:
                    # A PR from another repo is not in this clone, so its release cannot be looked up here.
                    if pr["repo"] != repo:
                        continue
                    pr["merge_strategy"] = commits.merge_strategy(pr["pr"], pr["sha"])
                    if strategy == "unknown":
                        strategy = pr["merge_strategy"]
                    copies = commits.copies(pr["pr"], pr["sha"])
                    n_copies += len(copies)
                    for sha in [pr["sha"]] + sorted(copies):
                        if not sha:
                            continue
                        v, known_commit = release_of(sha)
                        seen_commit |= known_commit
                        on_main = sha in commits.mainline
                        if v and on_main:
                            mainline.append(v)
                        if v and (best_version is None or Version(v) < Version(best_version)):
                            best_version, best_pr = v, pr["url"]
            fixed_in_mainline = _lowest(mainline)
            # via: did the earliest release come from the default branch, or from a commit on a
            # release branch that ships the fix earlier?
            if best_version is None:
                via = None
            elif fixed_in_mainline is not None and Version(fixed_in_mainline) == Version(best_version):
                via = "mainline"
            else:
                via = "backport"
            # released: a tag contains the fix; unreleased: merged but in no tag yet;
            # unknown: no clone, no merge commit, or git does not know the commit.
            status = "released" if best_version else ("unreleased" if seen_commit else "unknown")
            rows.append({"issue": iid, "prs": prs, "fixed_in": best_version, "status": status,
                         "fix_pr": best_pr or prs[0]["url"], "fixed_in_mainline": fixed_in_mainline,
                         "via": via, "merge_strategy": strategy, "n_copies": n_copies})
    return write_jsonl(out, rows)


# issue id -> its row in fixes.jsonl (empty if fixlink has not been run).
def load_fixes(path: Path = config.PROCESSED / "fixes.jsonl") -> dict[str, dict]:
    return {r["issue"]: r for r in read_jsonl(path)}


def coverage(fixes: dict[str, dict], processed: Path = config.PROCESSED) -> dict:
    """Coverage of fix linking over the issues the demo can return (those with a traceback)."""
    issues = [r for r in read_jsonl(processed / "issues.jsonl") if r["segments"]]
    originals = {p["original"] for p in read_jsonl(processed / "duplicates.jsonl")}

    def block(rows: list[dict]) -> dict:
        n = len(rows)
        st = Counter(fixes[r["id"]]["status"] if r["id"] in fixes else "no_linked_pr" for r in rows)
        return {"n": n, "linked": n - st["no_linked_pr"], "linked_share": round((n - st["no_linked_pr"]) / n, 3) if n else 0,
                "released": st["released"], "unreleased": st["unreleased"], "unknown": st["unknown"],
                "no_linked_pr": st["no_linked_pr"]}

    by_repo = defaultdict(list)
    for r in issues:
        by_repo[r["repo"]].append(r)
    completed = [r for r in issues if r.get("state") == "closed" and r.get("state_reason") == "completed"]
    linked = [fixes[r["id"]] for r in issues if r["id"] in fixes]
    return {
        "issues_with_traceback": block(issues),
        "closed_as_completed_with_traceback": block(completed),
        "duplicate_originals": block([r for r in issues if r["id"] in originals]),
        "by_repo": {repo: block(rows) for repo, rows in sorted(by_repo.items())},
        "via": dict(Counter(f.get("via") or "none" for f in linked)),
        "merge_strategy": dict(Counter(f.get("merge_strategy", "unknown") for f in linked)),
        "backport_earlier_than_mainline": sum(f.get("via") == "backport" for f in linked),
    }


def render_coverage(c: dict) -> str:
    lines = ["| Issues | n | linked to a PR | released | unreleased | unknown |", "|---|---|---|---|---|---|"]
    rows = [("with a traceback", c["issues_with_traceback"]),
            ("closed as completed, with a traceback", c["closed_as_completed_with_traceback"]),
            ("duplicate originals with a traceback", c["duplicate_originals"])]
    rows += [(repo, b) for repo, b in c["by_repo"].items()]
    for name, b in rows:
        lines.append(f"| {name} | {b['n']} | {b['linked']} ({b['linked_share']:.1%}) | {b['released']} | "
                     f"{b['unreleased']} | {b['unknown']} |")
    lines += ["", f"Release found via: {c['via']}",
              f"Merge strategy of the fixing PR: {c['merge_strategy']}",
              f"Backport ships the fix earlier than the main-line tag: {c['backport_earlier_than_mainline']}"]
    return "\n".join(lines)


# Columns the checker fills in: y / n / ? (cannot tell).
CHECK_FIELDS = ["pr_fixes_issue", "fixed_in_correct", "checker", "notes"]


def sample_check(n: int, out: Path, seed: int = 670) -> int:
    """A stratified random sample of released links (per repo and via) for manual checking."""
    fixes = [f for f in load_fixes().values() if f["status"] == "released"]
    strata = defaultdict(list)
    for f in fixes:
        strata[(f["issue"].split("#")[0], f.get("via") or "mainline")].append(f)
    rng = random.Random(seed)
    picked = []
    # Round-robin over strata so small strata (backports, small repos) are represented.
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(strata.items())}
    while len(picked) < n and any(pools.values()):
        for k in list(pools):
            if pools[k] and len(picked) < n:
                picked.append(pools[k].pop())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["issue_url", "fix_pr", "fixed_in", "fixed_in_mainline", "via", "merge_strategy"] + CHECK_FIELDS)
        for f in picked:
            repo, num = f["issue"].split("#")
            w.writerow([f"https://github.com/{repo}/issues/{num}", f["fix_pr"], f["fixed_in"],
                        f.get("fixed_in_mainline"), f.get("via"), f.get("merge_strategy")] + [""] * len(CHECK_FIELDS))
    return len(picked)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def score_check(path: Path) -> dict:
    """Accuracy of the filled-in manual check; '?' answers are counted but left out of accuracy."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {"n_rows": len(rows)}
    for field in ("pr_fixes_issue", "fixed_in_correct"):
        ans = [r[field].strip().lower()[:1] for r in rows if r[field].strip()]
        k, n = ans.count("y"), ans.count("y") + ans.count("n")
        out[field] = {"checked": n, "correct": k, "accuracy": round(k / n, 3) if n else None,
                      "wilson95": wilson(k, n), "cannot_tell": ans.count("?")}
    by_via = defaultdict(lambda: [0, 0])
    for r in rows:
        a = r["fixed_in_correct"].strip().lower()[:1]
        if a in ("y", "n"):
            by_via[r["via"] or "none"][1] += 1
            by_via[r["via"] or "none"][0] += a == "y"
    out["fixed_in_correct_by_via"] = {k: {"correct": c, "checked": n} for k, (c, n) in by_via.items()}
    return out


def main(args) -> None:
    out_dir = config.RUNS / "fixlink"
    if args.score_check:
        res = score_check(Path(args.score_check))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manual_check_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
        return
    if args.sample_check:
        n = sample_check(args.sample_check, out_dir / "manual_check.csv")
        print(f"wrote {n} links to check to {out_dir / 'manual_check.csv'}")
        return
    if args.report:
        c = coverage(load_fixes())
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "coverage.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
        md = render_coverage(c)
        (out_dir / "coverage.md").write_text(md, encoding="utf-8")
        print(md)
        return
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
    p.add_argument("--report", action="store_true",
                   help="write coverage of the existing fixes.jsonl to runs/fixlink/coverage.{md,json}")
    p.add_argument("--sample-check", type=int, metavar="N",
                   help="write N released links (stratified by repo and via) to runs/fixlink/manual_check.csv")
    p.add_argument("--score-check", metavar="CSV", help="score a filled-in manual_check.csv")
