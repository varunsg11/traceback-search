# The comments crawl must get past GitHub's page cap by restarting with since=<last updated_at>.
# Written with help from Claude (AI assistant).
import json

from tbsearch import crawl


class FakeGitHub:
    """Serves comments ordered by updated_at, 2 per page, at most CAP pages per listing."""

    CAP = 2

    def __init__(self, comments):
        self.comments = sorted(comments, key=lambda c: (c["updated_at"], c["id"]))
        self.listings = []

    def pages(self, path, params, start_url=None, max_pages=None):
        since = params.get("since")
        self.listings.append(since)
        rows = [c for c in self.comments if since is None or c["updated_at"] >= since]
        chunks = [rows[i:i + 2] for i in range(0, len(rows), 2)][:self.CAP]
        for i, chunk in enumerate(chunks):
            yield (f"next{i}" if i + 1 < len(chunks) else None), chunk


def _comment(i, t, body="Duplicate of #1"):
    return {"id": i, "issue_url": f"https://api.github.com/repos/o/r/issues/{i + 10}", "body": body,
            "created_at": t, "updated_at": t, "user": {"login": "m"}, "author_association": "MEMBER"}


def test_comments_continue_past_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(crawl, "COMMENT_PAGE_CAP", FakeGitHub.CAP)
    # 9 comments; ids 4 and 5 share an update time that falls on a window boundary
    times = ["t1", "t2", "t3", "t4", "t4", "t5", "t6", "t7", "t8"]
    comments = [_comment(i, t) for i, t in enumerate(times)]
    comments.append(_comment(99, "t9", body="unrelated"))
    gh = FakeGitHub(comments)
    state_path = tmp_path / "state.json"
    n = crawl.crawl_comments(gh, "o/r", tmp_path, {}, state_path)
    ids = [json.loads(line)["id"] for line in (tmp_path / "comments.jsonl").read_text().splitlines()]
    assert sorted(ids) == list(range(9)) and len(ids) == n == 9  # all kept, none twice
    assert len(gh.listings) > 1 and gh.listings[0] is None       # it opened new windows
    assert json.loads(state_path.read_text())["comments:updated"]["done"]
    assert crawl.crawl_comments(gh, "o/r", tmp_path, json.loads(state_path.read_text()),
                                state_path) == "done earlier"
