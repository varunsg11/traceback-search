# End-to-end test on a tiny synthetic crawl: build -> index -> evaluate -> search.
# Written with help from Claude (AI assistant).
import importlib
import json


def _tb(module_path, func, exc, msg):
    return (f"Traceback (most recent call last):\n"
            f'  File "/u/app.py", line 3, in <module>\n    main()\n'
            f'  File "/env/lib/python3.11/site-packages/{module_path}.py", line 10, in {func}\n'
            f"    raise {exc}\n{exc}: {msg}\n")


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("TBSEARCH_ROOT", str(tmp_path))
    from tbsearch import config

    importlib.reload(config)
    import tbsearch.corpus as corpus
    import tbsearch.evaluate as evaluate
    import tbsearch.fixlink as fixlink
    import tbsearch.index as index
    import tbsearch.rank as rank

    for mod in (corpus, fixlink, index, rank, evaluate):
        importlib.reload(mod)

    bugs = [("pandas/core/apply", "agg", "ValueError", "No objects to concatenate"),
            ("pandas/core/frame", "__getitem__", "KeyError", "'col'"),
            ("pandas/io/parsers/readers", "read_csv", "ParserError", "Error tokenizing data"),
            ("pandas/core/indexing", "_getitem_axis", "IndexError", "single positional indexer is out-of-bounds")]
    issues, comments, n = [], [], 1
    for i, b in enumerate(bugs):
        for copy in range(3):  # original, then two later duplicates
            issues.append({"number": n, "title": f"bug {i} report {copy}", "body": _tb(*b),
                           "state": "closed", "state_reason": "completed",
                           "created_at": f"2024-0{i + 1}-0{copy + 1}T00:00:00Z", "closed_at": None,
                           "url": f"https://github.com/o/r/issues/{n}", "user": "u",
                           "author_association": "NONE", "labels": [], "n_comments": 1,
                           "is_pr": False, "merged_at": None})
            if copy:
                comments.append({"id": n, "issue_number": n, "body": f"Duplicate of #{n - copy}",
                                 "created_at": "2024-06-01T00:00:00Z", "user": "m",
                                 "author_association": "MEMBER"})
            n += 1
    raw = tmp_path / "data" / "raw" / "o__r"
    _write(raw / "issues.jsonl", issues)
    _write(raw / "comments.jsonl", comments)
    _write(raw / "pulls.jsonl", [{"number": 100, "title": "Fix agg", "body": "Closes #1",
                                  "merged_at": "2024-02-01T00:00:00Z", "merge_commit_sha": None,
                                  "base_ref": "main", "url": "https://github.com/o/r/pull/100"}])

    summary = corpus.build()
    assert summary["issues"] == 12 and summary["issues_with_traceback"] == 12
    assert summary["duplicate_pairs"] == 8
    assert fixlink.build_fixes(clone=False) == 1
    index.build_index("t", dense_model=None)

    result = evaluate.run("t", dev_frac=0.25, no_tune=False, use_ltr=True, use_dense=False, name="t")
    assert result["metrics"]["tbsim"]["R@10"] == 1.0
    assert result["metrics"]["rrf"]["MRR"] > 0.5
    assert {"tbsim_nonorm", "tbsim_uniform", "tbsim_set", "rrf_no_tbsim"} <= set(result["metrics"])
    # LTR needs LightGBM, which cannot load on macOS without libomp; then the run skips it.
    assert ("ltr" in result["metrics"]) == (evaluate.load_lightgbm() is not None)
    assert len(result["tuning"]) == 9
    assert (tmp_path / "runs" / "t" / "report.md").exists()

    s = rank.Searcher("t", use_dense=False)
    hits, qsegs = s.search(_tb(*bugs[0]), k=3)
    assert qsegs and hits[0].title.startswith("bug 0")
    assert any(h.fix for h in hits)


def test_ltr_skips_when_lightgbm_cannot_load(monkeypatch):
    # Simulates macOS without libomp, where `import lightgbm` raises OSError.
    import builtins

    from tbsearch import evaluate

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise OSError("dlopen(lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert evaluate.load_lightgbm() is None
    res = [{"details": {0: {}, 1: {}}, "relevant": {0}, "ids": {}}]
    evaluate.ltr(res, res)  # must not raise
    assert "ltr" not in res[0]["ids"]
