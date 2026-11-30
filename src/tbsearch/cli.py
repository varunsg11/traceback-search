"""Command-line interface: python -m tbsearch <command> (or `tbsearch <command>` once installed).

Pipeline order: crawl -> build -> fixlink -> index -> evaluate, then search / run / serve.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import argparse

from . import app, corpus, crawl, evaluate, fixlink, index, web


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tbsearch", description=__doc__)
    # One sub-parser per pipeline step; required=True makes a bare `tbsearch` print usage and exit.
    sub = parser.add_subparsers(dest="command", required=True)

    # Each sub-command maps to one module: the module adds its own options and provides the handler.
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
    p.add_argument("--json", action="store_true", help="print the results as JSON instead of text")
    app.add_method(p)
    p.set_defaults(func=app.cmd_search)

    p = sub.add_parser("run", help="run a command and search for its traceback if it crashes")
    app.add_common(p)
    p.add_argument("--json", action="store_true",
                   help="print the results as one JSON line on stderr instead of text")
    app.add_method(p)
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- python script.py [args]")
    p.set_defaults(func=app.cmd_run)

    p = sub.add_parser("serve", help="web page for the demo (FastAPI)")
    app.add_common(p)
    p.add_argument("--host", default="127.0.0.1",
                   help="address to bind (default: localhost only; 0.0.0.0 exposes it on the network)")
    p.add_argument("--port", type=int, default=7860, help="port for the demo page")
    p.set_defaults(func=web.cmd_serve)

    # set_defaults(func=...) stored each handler above, so dispatching is a single call.
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
