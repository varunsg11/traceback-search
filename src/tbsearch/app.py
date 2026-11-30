"""User-facing entry points.

  tbsearch search [file]        search for a traceback read from a file or stdin
  tbsearch run -- <command>     run a command; if it crashes with a Python traceback, search for it
  tbsearch serve                web page (see web.py)

search and run take --json to print the results as JSON (rank.hits_json) instead of text, and
--method to show one ranker (bm25_raw, bm25_tb, dense, tbsim) instead of the fused ranking (rrf).
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import tbparse
from .rank import METHODS, Searcher, format_hits, hits_json


# `tbsearch search [file]`: read a traceback, rank the corpus, print the fused top k.
def cmd_search(args) -> None:
    text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    searcher = Searcher(args.index, use_dense=not args.no_dense)
    try:
        hits, qsegs = searcher.search(text, args.k, args.method)
    except ValueError as e:  # the chosen ranker did not run (e.g. tbsim on a query with no traceback)
        raise SystemExit(f"tbsearch: {e}")
    if args.json:
        print(json.dumps(hits_json(hits, qsegs, args.method), indent=2, ensure_ascii=False))
    else:
        print(format_hits(hits, qsegs, args.method))


def cmd_run(args) -> None:
    """`tbsearch run -- <command>`: run the command and, if it crashes with a traceback, search for it."""
    # argparse.REMAINDER keeps the "--" separator; drop it.
    command = args.command[1:] if args.command and args.command[0] == "--" else list(args.command)
    if not command:
        raise SystemExit("usage: tbsearch run -- python your_script.py [args]")
    if command[0].endswith(".py"):
        command = [sys.executable, *command]  # `tbsearch run script.py` runs it with this Python
    else:
        # Windows CreateProcess does not resolve relative paths like .venv/Scripts/python.exe.
        command[0] = shutil.which(command[0]) or command[0]
    # Only stderr is captured (Python prints tracebacks there); stdout goes straight to the terminal.
    proc = subprocess.Popen(command, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace")
    captured = []
    for line in proc.stderr:  # pass stderr through live while keeping a copy
        sys.stderr.write(line)
        captured.append(line)
    code = proc.wait()
    text = "".join(captured)
    # Search only when the command failed and printed a Python traceback.
    if code != 0 and tbparse.has_traceback(text):
        if not args.json:
            print("\n" + "=" * 70 + "\nThe command crashed. Searching for matching bug reports...\n",
                  file=sys.stderr)
        searcher = Searcher(args.index, use_dense=not args.no_dense)
        try:
            hits, qsegs = searcher.search(text, args.k, args.method)
        except ValueError as e:
            # Report it but keep the command's own exit status below.
            print(f"tbsearch: {e}", file=sys.stderr)
            sys.exit(code)
        # stdout stays the command's own output, so the results go to stderr in both modes; with
        # --json they are one line after the traceback, which a caller can take as the last line.
        if args.json:
            print(json.dumps(hits_json(hits, qsegs, args.method), ensure_ascii=False), file=sys.stderr)
        else:
            print(format_hits(hits, qsegs, args.method), file=sys.stderr)
    # Exit with the command's own status, so callers see the original result.
    sys.exit(code)


# Options shared by search, run and serve: index name, number of results, and whether to use E5.
def add_common(p) -> None:
    p.add_argument("--index", default="default", help="index folder name under indexes/")
    p.add_argument("-k", type=int, default=10, help="number of results to show")
    p.add_argument("--no-dense", action="store_true", help="ignore dense embeddings")


# --method for search and run (serve shows every ranker on the page).
def add_method(p) -> None:
    p.add_argument("--method", choices=METHODS, default="rrf",
                   help="ranker to show (default: rrf, the fused ranking)")
