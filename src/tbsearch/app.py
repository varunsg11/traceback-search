"""User-facing entry points.

  tbsearch search [file]        search for a traceback read from a file or stdin
  tbsearch run -- <command>     run a command; if it crashes with a Python traceback, search for it
  tbsearch serve                web page (see web.py)
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import tbparse
from .rank import Searcher, format_hits


def cmd_search(args) -> None:
    text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    searcher = Searcher(args.index, use_dense=not args.no_dense)
    hits, qsegs = searcher.search(text, args.k)
    print(format_hits(hits, qsegs))


def cmd_run(args) -> None:
    command = args.command[1:] if args.command and args.command[0] == "--" else list(args.command)
    if not command:
        raise SystemExit("usage: tbsearch run -- python your_script.py [args]")
    if command[0].endswith(".py"):
        command = [sys.executable, *command]  # `tbsearch run script.py` runs it with this Python
    else:
        # Windows CreateProcess does not resolve relative paths like .venv/Scripts/python.exe.
        command[0] = shutil.which(command[0]) or command[0]
    proc = subprocess.Popen(command, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace")
    captured = []
    for line in proc.stderr:  # pass stderr through live while keeping a copy
        sys.stderr.write(line)
        captured.append(line)
    code = proc.wait()
    text = "".join(captured)
    if code != 0 and tbparse.has_traceback(text):
        print("\n" + "=" * 70 + "\nThe command crashed. Searching for matching bug reports...\n",
              file=sys.stderr)
        searcher = Searcher(args.index, use_dense=not args.no_dense)
        hits, qsegs = searcher.search(text, args.k)
        print(format_hits(hits, qsegs), file=sys.stderr)
    sys.exit(code)


def add_common(p) -> None:
    p.add_argument("--index", default="default")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--no-dense", action="store_true", help="ignore dense embeddings")
