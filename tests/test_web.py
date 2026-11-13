# The web demo's payload builders and HTTP endpoints, on a tiny synthetic corpus.
# Written with help from Claude (AI assistant).
import importlib
import json

import pytest


def _tb(func, exc, msg):
    return ("Traceback (most recent call last):\n"
            '  File "/u/app.py", line 3, in <module>\n    main()\n'
            f'  File "/env/lib/python3.11/site-packages/pandas/core/frame.py", line 10, in {func}\n'
            f"    raise {exc}\n{exc}: {msg}\n")


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("TBSEARCH_ROOT", str(tmp_path))
    from tbsearch import config

    importlib.reload(config)
    import tbsearch.corpus as corpus
    import tbsearch.evaluate as evaluate
    import tbsearch.fixlink as fixlink
    import tbsearch.index as index
    import tbsearch.rank as rank
    import tbsearch.web as web

    for mod in (corpus, fixlink, index, rank, evaluate, web):
        importlib.reload(mod)

    def issue(n, title, body):
        return {"number": n, "title": title, "body": body, "state": "closed",
                "state_reason": "completed", "created_at": f"2024-01-0{n}T00:00:00Z",
                "closed_at": None, "url": f"https://github.com/o/r/issues/{n}", "user": "u",
                "author_association": "NONE", "labels": [], "n_comments": 1, "is_pr": False,
                "merged_at": None}

    rows = [issue(1, "getitem fails", _tb("__getitem__", "KeyError", "'col'")),
            issue(2, "getitem fails again", _tb("__getitem__", "KeyError", "'other'")),
            issue(3, "agg fails", _tb("agg", "ValueError", "No objects to concatenate")),
            issue(4, "question about plotting", "How do I rotate the axis labels?")]
    raw = tmp_path / "data" / "raw" / "o__r"
    raw.mkdir(parents=True)
    (raw / "issues.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (raw / "comments.jsonl").write_text(json.dumps(
        {"id": 1, "issue_number": 2, "body": "Duplicate of #1", "created_at": "2024-06-01T00:00:00Z",
         "user": "m", "author_association": "MEMBER"}) + "\n", encoding="utf-8")
    (raw / "pulls.jsonl").write_text(json.dumps(
        {"number": 100, "title": "Fix getitem", "body": "Closes #1", "merged_at": "2024-02-01T00:00:00Z",
         "merge_commit_sha": None, "base_ref": "main", "url": "https://github.com/o/r/pull/100"}) + "\n",
        encoding="utf-8")
    corpus.build()
    fixlink.build_fixes(clone=False)
    index.build_index("t", dense_model=None)
    return web, rank.Searcher("t", use_dense=False)


def test_search_payload(web, tmp_path):
    web, searcher = web
    relevance = web.load_relevance()
    assert relevance == {"o/r#2": {"o/r#1"}}

    r = web.search_payload(searcher, _tb("__getitem__", "KeyError", "'other'"), 5, "o/r#2", relevance)
    assert r["excluded"] == "o/r#2" and "o/r#2" not in r["hits"] and r["n_docs"] == 3
    assert r["methods"]["rrf"][0] == "o/r#1" and r["methods"]["tbsim"][0] == "o/r#1"
    assert "dense" not in r["methods"]
    hit = r["hits"]["o/r#1"]
    assert hit["known_duplicate"] and hit["ranks"]["rrf"] == 1
    assert hit["fix"]["fix_pr"].endswith("/pull/100") and hit["fix"]["status"] == "unknown"
    assert hit["match"]["n_shared"] == 1
    assert [f["shared"] for f in hit["match"]["frames"]] == [False, True]  # user frame, library frame
    assert r["known_duplicates"] == {"o/r#1": {m: 1 for m in r["methods"]}}
    assert [f["kind"] for f in r["query"][0]["frames"]] == ["user", "lib"]

    plain = web.search_payload(searcher, "rotate axis labels", 5)
    assert plain["query"] == [] and set(plain["methods"]) == {"bm25_raw", "rrf"}
    assert plain["methods"]["bm25_raw"][0] == "o/r#4" and plain["hits"]["o/r#4"]["match"] is None


def test_examples_and_info(web):
    web, searcher = web
    examples = web.examples_payload(searcher, web.load_relevance())
    assert examples[0]["id"] == "o/r#2" and examples[0]["has_known_duplicate"]
    assert examples[0]["text"].startswith("Traceback")
    info = web.info_payload(searcher, "t")
    assert info["n_docs"] == 4 and info["n_with_traceback"] == 3 and info["repos"] == ["o/r"]
    assert info["methods"] == ["bm25_raw", "bm25_tb", "tbsim", "rrf"]
    assert info["eval"] is None and info["stats"]["duplicate_pairs"] == 1


def test_http(web):
    web, _ = web
    from fastapi.testclient import TestClient

    client = TestClient(web.create_app("t", use_dense=False))
    assert "tbsearch" in client.get("/").text
    assert client.get("/api/info").json()["n_docs"] == 4
    r = client.post("/api/search", json={"text": _tb("agg", "ValueError", "No objects"), "k": 2})
    assert r.status_code == 200 and r.json()["methods"]["rrf"][0] == "o/r#3"
    assert client.post("/api/search", json={"k": 2}).status_code == 422
