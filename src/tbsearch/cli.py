"""Command-line interface: python -m tbsearch <command> (or `tbsearch <command>` once installed).

Pipeline order: crawl -> build -> fixlink -> index -> evaluate, then search / run / serve.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import argparse

from . import app, corpus, crawl, evaluate, fixlink, index


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tbsearch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("crawl", help="download issues, comments and merged PRs from GitHub")
    crawl.add_arguments(p)
    p.set_defaults(func=crawl.main)

    p = sub.add_parser("build", help="parse tracebacks, build issues.jsonl and duplicates.jsonl")
    corpus.add_arguments(p)
    p.set_defaults(func=corpus.main)

    p = sub.add_parser("fixlink", help="link issues to fixing PRs and fixed-in releases")
    fixlink.add_arguments(p)
    p.set_defaults(func=fixlink.main)

    p = sub.add_parser("index", help="build BM25, traceback and dense indexes")
    index.add_arguments(p)
    p.set_defaults(func=index.main)

    p = sub.add_parser("evaluate", help="duplicate-pair evaluation with ablations")
    evaluate.add_arguments(p)
    p.set_defaults(func=evaluate.main)

    p = sub.add_parser("search", help="search for a traceback from a file or stdin")
    p.add_argument("file", nargs="?", help="file with the traceback (default: stdin)")
    app.add_common(p)
    p.set_defaults(func=app.cmd_search)

    p = sub.add_parser("run", help="run a command and search for its traceback if it crashes")
    app.add_common(p)
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- python script.py [args]")
    p.set_defaults(func=app.cmd_run)

    p = sub.add_parser("serve", help="Gradio web page")
    app.add_common(p)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    p.set_defaults(func=app.cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
