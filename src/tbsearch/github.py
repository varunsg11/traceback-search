"""Minimal GitHub REST client with page-based pagination and rate-limit handling."""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import sys
import time
from collections.abc import Iterator

import requests

# Base URL for every REST call. Cursor URLs from the Link header are already absolute and are
# used as given (see GitHub.get and GitHub.pages).
API = "https://api.github.com"


# Raised for failures that retrying will not fix (for example HTTP 401 or 422).
class GitHubError(RuntimeError):
    pass


class GitHub:
    def __init__(self, token: str | None = None, max_retries: int = 6):
        self.session = requests.Session()
        # One session reuses the HTTPS connection. The headers pin the documented API version.
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "tbsearch-csce670",
            }
        )
        # Without a token GitHub allows 60 requests per hour; with one, 5,000.
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.authenticated = bool(token)
        self.max_retries = max_retries
        self.requests_made = 0

    def get(self, path: str, params: dict | None = None) -> requests.Response:
        url = path if path.startswith("http") else f"{API}{path}"
        # Retry loop: network errors and 5xx responses back off exponentially; rate limits wait until
        # GitHub says the limit resets.
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=60)
            except requests.RequestException as exc:
                wait = min(60, 2**attempt)
                _log(f"network error ({exc}); retrying in {wait}s")
                time.sleep(wait)
                continue
            self.requests_made += 1
            if resp.status_code == 200:
                return resp
            # 403 also means "no permission", so we only wait when the response says it is a rate limit.
            if resp.status_code in (403, 429):
                wait = _rate_limit_wait(resp)
                if wait is not None:
                    _log(f"rate limited; waiting {wait:.0f}s")
                    time.sleep(wait)
                    continue
            if resp.status_code in (404, 410, 451):
                return resp  # caller decides (missing repo, issues disabled, blocked)
            if resp.status_code >= 500:
                wait = min(120, 2**attempt * 2)
                _log(f"HTTP {resp.status_code}; retrying in {wait}s")
                time.sleep(wait)
                continue
            raise GitHubError(f"GET {url} -> HTTP {resp.status_code}: {resp.text[:300]}")
        raise GitHubError(f"GET {url} failed after {self.max_retries} attempts")

    def pages(
        self, path: str, params: dict, start_url: str | None = None, max_pages: int | None = None
    ) -> Iterator[tuple[str | None, list[dict]]]:
        """Yield (next_url, items), following the Link rel="next" cursor.

        GitHub rejects page numbers past 1,000 results on large repos (HTTP 422) and expects
        cursor pagination, so we always follow the next link. Saving next_url lets a crawl
        resume. next_url is None on the last page. A 404/410/451 yields one empty page.
        """
        # A saved cursor URL already carries the query string, so params go only with the first request.
        url, query = (start_url, None) if start_url else (path, params)
        fetched = 0
        while url and (max_pages is None or fetched < max_pages):
            resp = self.get(url, query)
            if resp.status_code != 200:
                _log(f"GET {url} -> HTTP {resp.status_code}; skipping this endpoint")
                yield None, []
                return
            # requests parses the Link header into resp.links.
            nxt = resp.links.get("next", {}).get("url")
            yield nxt, resp.json()
            fetched += 1
            url, query = nxt, None


def _rate_limit_wait(resp: requests.Response) -> float | None:
    """Seconds to wait if this 403/429 is a rate limit, else None."""
    # Checked in order: Retry-After (sent with secondary limits), the primary hourly limit, and the
    # "secondary rate limit" message that sometimes comes without headers.
    retry_after = resp.headers.get("Retry-After")
    if retry_after:
        return float(retry_after) + 1
    if resp.headers.get("X-RateLimit-Remaining") == "0":
        # X-RateLimit-Reset is a Unix timestamp; 2 extra seconds cover small clock differences.
        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        return max(1.0, reset - time.time() + 2)
    if "secondary rate limit" in resp.text.lower():
        return 60.0
    return None


def _log(msg: str) -> None:
    print(f"[github] {msg}", file=sys.stderr, flush=True)
