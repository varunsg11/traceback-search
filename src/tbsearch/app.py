"""User-facing entry points.

  tbsearch search [file]        search for a traceback read from a file or stdin
  tbsearch run -- <command>     run a command; if it crashes with a Python traceback, search for it
  tbsearch serve                Gradio web page
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import tbparse
from .rank import NO_FIX, Hit, Searcher, fix_summary, format_hits

MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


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


def _md(s: str) -> str:
    return MD_SPECIAL.sub(r"\\\1", s)


def render_markdown(hits: list[Hit], qsegs: list[tbparse.Segment]) -> str:
    out = []
    if qsegs:
        last = qsegs[-1]
        frames = [f.key for f in last.matched_frames()][-3:]
        out.append(f"**Parsed:** `{last.exc_type or 'no exception line'}` {_md(last.message[:120])}")
        if frames:
            out.append("**Last library frames:** " + " → ".join(f"`{f}`" for f in frames))
    else:
        out.append("_No Python traceback found; searching the text only._")
    out.append("")
    if not hits:
        out.append("No matching issues.")
    for h in hits:
        state = h.state if not h.state_reason else f"{h.state} ({h.state_reason})"
        out.append(f"{h.rank}. **[{_md(h.id)}]({h.url})**: {_md(h.title)}  ")
        bits = [state]
        tb = h.components.get("tb_components")
        if tb:
            bits.append(f"traceback match {tb['score']:.2f} (frames {tb['frames']:.2f}, "
                        f"type {tb['type']:.1f}, message {tb['message']:.2f})")
        if h.fix:
            summary = fix_summary(h.fix)
            summary = f"**{summary}**" if h.fix.get("fixed_in") else summary
            bits.append(f"{summary}, [fix PR]({h.fix['fix_pr']})")
        else:
            bits.append(NO_FIX)
        out.append("   " + " · ".join(bits))
    return "\n".join(out)


def cmd_serve(args) -> None:
    import gradio as gr

    searcher = Searcher(args.index, use_dense=not args.no_dense)

    def do_search(text: str, k: float) -> str:
        if not text.strip():
            return "Paste a traceback first."
        hits, qsegs = searcher.search(text, int(k))
        return render_markdown(hits, qsegs)

    with gr.Blocks() as demo:
        gr.Markdown("# Traceback-Aware Retrieval of Python Bug Reports\n"
                    f"Paste a Python traceback. Searching {len(searcher.meta):,} GitHub issues.")
        inp = gr.Textbox(lines=14, label="Traceback", placeholder="Traceback (most recent call last):\n  ...")
        k = gr.Slider(1, 20, value=10, step=1, label="Results")
        btn = gr.Button("Search", variant="primary")
        out = gr.Markdown()
        btn.click(do_search, [inp, k], out)
        inp.submit(do_search, [inp, k], out)
    demo.launch(server_port=args.port, share=args.share)


def add_common(p) -> None:
    p.add_argument("--index", default="default")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--no-dense", action="store_true", help="ignore dense embeddings")
