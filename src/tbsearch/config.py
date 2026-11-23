"""Paths, the GitHub token and the repository list."""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import os
from pathlib import Path

# Project root: two folders above this file (src/tbsearch/ -> repo root), unless TBSEARCH_ROOT
# points somewhere else.
ROOT = Path(os.environ.get("TBSEARCH_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"            # crawl output, one folder per repo
PROCESSED = DATA / "processed"  # issues.jsonl, duplicates.jsonl, fixes.jsonl, stats.json
CLONES = DATA / "clones"      # treeless git clones used for fixed-in lookups
INDEXES = ROOT / "indexes"
RUNS = ROOT / "runs"

# The large E5 model is meant for HPRC; on a laptop pass --dense-model intfloat/e5-small-v2.
DEFAULT_DENSE_MODEL = "intfloat/e5-large-v2"


def load_token() -> str | None:
    """Return GITHUB_TOKEN from the environment or from ROOT/.env (never printed)."""
    # python-dotenv is optional: without it only the environment variable is read.
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return os.environ.get("GITHUB_TOKEN") or None


def read_repo_list(path: str | Path | None = None) -> list[str]:
    """owner/repo names from a list file (default configs/repos.txt), one per line."""
    path = Path(path) if path else CONFIGS / "repos.txt"
    repos = []
    for line in path.read_text(encoding="utf-8").splitlines():
        # Everything after '#' is a comment; blank lines are skipped.
        line = line.split("#", 1)[0].strip()
        if line:
            repos.append(line)
    return repos


def repo_dirname(repo: str) -> str:
    """'pandas-dev/pandas' -> 'pandas-dev__pandas'."""
    return repo.replace("/", "__")


# Inverse of repo_dirname. GitHub owner names cannot contain underscores, so the first '__' is
# always the owner/repo separator.
def dirname_repo(name: str) -> str:
    return name.replace("__", "/", 1)
