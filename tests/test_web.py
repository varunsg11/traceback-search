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


def _cli():
    import tbsearch.app as app
    import tbsearch.cli as cli

    importlib.reload(app)
    importlib.reload(cli)
    return cli


def test_search_json_and_default_text(web, tmp_path, capsys):
    cli = _cli()
    q = tmp_path / "q.txt"
    q.write_text(_tb("__getitem__", "KeyError", "'col'"), encoding="utf-8")

    # Without --json the text output is unchanged.
    cli.main(["search", str(q), "--index", "t", "--no-dense", "-k", "2"])
    assert capsys.readouterr().out.startswith("Parsed: KeyError: 'col'")

    cli.main(["search", str(q), "--index", "t", "--no-dense", "-k", "2", "--json"])
    r = json.loads(capsys.readouterr().out)
    assert r["query"]["has_traceback"]
    assert r["query"]["segments"] == [{"exc_type": "KeyError", "message": "'col'", "chained": None,
                                       "frames": ["pandas.core.frame:__getitem__"]}]
    assert [h["rank"] for h in r["hits"]] == [1, 2]
    top = r["hits"][0]
    assert top["id"] == "o/r#1" and top["url"] == "https://github.com/o/r/issues/1"
    assert set(top["scores"]) == {"bm25_raw", "bm25_tb", "tbsim"}
    assert top["traceback_match"]["score"] > 0
    assert top["fix"]["fix_pr"].endswith("/pull/100") and top["fix"]["fixed_in"] is None
    assert top["fix"]["summary"] == "fix PR found, release unknown"
    assert all(h["fix"] is None for h in r["hits"] if h["id"] != "o/r#1")


def test_run_json_goes_to_stderr(web, tmp_path, capsys):
    cli = _cli()
    script = tmp_path / "crash.py"
    script.write_text("print('hello')\nraise KeyError('col')\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--index", "t", "--no-dense", "-k", "1", "--json", "--", str(script)])
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "Searching for matching bug reports" not in err
    r = json.loads(err.strip().splitlines()[-1])
    assert r["query"]["segments"][-1]["exc_type"] == "KeyError" and len(r["hits"]) == 1


def test_search_method_matches_page_rankings(web, tmp_path, capsys):
    web_mod, searcher = web
    cli = _cli()
    text = _tb("__getitem__", "KeyError", "'col'")
    q = tmp_path / "q.txt"
    q.write_text(text, encoding="utf-8")
    page = web_mod.search_payload(searcher, text, 3)["methods"]

    for method in ("bm25_raw", "bm25_tb", "tbsim", "rrf"):
        cli.main(["search", str(q), "--index", "t", "--no-dense", "-k", "3", "--json",
                  "--method", method])
        r = json.loads(capsys.readouterr().out)
        assert r["method"] == method and [h["id"] for h in r["hits"]] == page[method]

    # Each ranker's own score is reported, and the text output names the ranker.
    hits, _ = searcher.search(text, 3, "bm25_raw")
    assert [h.score for h in hits] == [h.components["bm25_raw"] for h in hits]
    cli.main(["search", str(q), "--index", "t", "--no-dense", "-k", "1", "--method", "tbsim"])
    assert "Ranker: tbsim" in capsys.readouterr().out
    cli.main(["search", str(q), "--index", "t", "--no-dense", "-k", "1"])
    assert "Ranker:" not in capsys.readouterr().out  # default output unchanged

    with pytest.raises(ValueError):
        searcher.search(text, 3, "nope")


def test_method_not_available(web, tmp_path, capsys):
    cli = _cli()
    q = tmp_path / "plain.txt"
    q.write_text("rotate axis labels", encoding="utf-8")  # no traceback, so tbsim does not run
    with pytest.raises(SystemExit) as e:
        cli.main(["search", str(q), "--index", "t", "--no-dense", "--method", "tbsim"])
    assert "not available" in str(e.value.code) and "bm25_raw, rrf" in str(e.value.code)

    # run still exits with the command's own status when the ranker is missing.
    script = tmp_path / "crash.py"
    script.write_text("raise KeyError('col')\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--index", "t", "--no-dense", "--method", "dense", "--", str(script)])
    assert e.value.code == 1 and "ranker 'dense' is not available" in capsys.readouterr().err
