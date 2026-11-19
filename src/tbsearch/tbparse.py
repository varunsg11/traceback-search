"""Find Python tracebacks in issue Markdown and normalize them.

extract(text) returns one Segment per "Traceback (most recent call last)" block: exception
type, message and frames, plus how it is chained to the previous block ("During handling of
the above exception ..." = "context", "The above exception was the direct cause ..." = "cause").
Two printers are supported: plain CPython and IPython/Jupyter (old "path in func()" frames and
IPython 8 "File path:line, in func" frames).

normalize(segments, known_packages) maps every frame path to a module and a kind:
  lib     site-packages / dist-packages, or a source checkout of a known package
  stdlib  the standard library (including <frozen ...> modules)
  user    the reporter's own code, notebooks and <stdin> (treated as noise when matching)
Line numbers, absolute paths and memory addresses are dropped. Named tbparse so it does not
shadow the stdlib traceback module.
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass, field

# --- line patterns -----------------------------------------------------------------------
# PY_HEADER: the line CPython prints before the frames. IPY_HEADER: IPython's version, which also
# names the exception, e.g. "KeyError    Traceback (most recent call last)".
PY_HEADER = re.compile(r"Traceback \(most recent call last\):")
IPY_HEADER = re.compile(r"^\s*(?P<type>[A-Za-z_][\w.]*)\s{2,}Traceback \(most recent call last\)\s*$")
# PY_FILE: a CPython frame line, File "path", line N, in func.
PY_FILE = re.compile(r'^(?P<indent>\s*)File "(?P<path>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>.+?))?\s*$')
# IPython 8+ frame lines ("File path:N, in func", "Cell In[3], line 2"), older IPython frames
# ("path in func(args)") and the numbered source lines IPython prints around them.
IPY_FILE_NEW = re.compile(r"^File\s+(?P<path>.+?):(?P<line>\d+)(?:,\s+in\s+(?P<func>.+?))?\s*$")
IPY_CELL = re.compile(r"^(?:Cell|Input)\s+In\s*\[\s*\d*\s*\](?:,\s*line\s+\d+)?(?:,\s*in\s+(?P<func>.+?))?\s*$")
IPY_FILE_OLD = re.compile(r"^(?P<path><[^>]+>|\S.*?\.(?:py|pyx|pxd|so|pyd))\s+in\s+(?P<func>[^\s(]+)")
IPY_CODE = re.compile(r"^(?:-*>\s*)?\d+\s|^-+>")
# Lines the parsers skip: dashed separators, the ^^^/~~~ underlines of Python 3.11+, and
# "[Previous line repeated N more times]" markers.
SEPARATOR = re.compile(r"^-{10,}$")
CARET = re.compile(r"^[\s^~]+$")
REPEAT = re.compile(r"^\[Previous line repeated \d+ more times?\]$|^\.\.\.\s*<\d+ lines?>\s*\.\.\.$")
# The two sentences Python prints between chained tracebacks.
CHAIN = {
    "During handling of the above exception, another exception occurred:": "context",
    "The above exception was the direct cause of the following exception:": "cause",
}
# The final "ExceptionType: message" line; dotted names such as pandas.errors.ParserError are allowed.
EXC_LINE = re.compile(r"^(?P<type>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::\s*(?P<msg>.*))?$")
# Terminal colour codes (also when the escape byte was lost on paste, as in "[0;31m") and
# Markdown quote markers ("> ") from replies that quote a traceback.
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|(?<![\w\[])\[(?:\d{1,3};)*\d{1,3}m")
QUOTE_PREFIX = re.compile(r"^\s*(?:>\s?)+")

# --- path normalization ----------------------------------------------------------------
# Anything under site-packages/ or dist-packages/ is library code; the rest of the path is the module.
SITE = re.compile(r"(?:site|dist)-packages/(.+)$")
# The standard library on POSIX (.../lib/python3.11/...) and on Windows (C:/.../Lib/...).
STDLIB = re.compile(r"/lib(?:64)?/(?:python|pypy)\d*(?:\.\d+)?t?/(?!site-packages/)(.+)$", re.I)
WIN_STDLIB = re.compile(r"^[A-Za-z]:/.*?/Lib/(?!site-packages/)(.+)$", re.I)
# <frozen importlib._bootstrap> and similar are stdlib; other <...> names (<stdin>, <string>) are
# user code.
FROZEN = re.compile(r"^<frozen ([\w.]+)>$")
PSEUDO_FILE = re.compile(r"^<[^/]*>$")
# File extensions to strip, including compiled extension modules such as
# _libs/hashtable.cpython-311-x86_64-linux-gnu.so.
EXT = re.compile(r"\.(?:py|pyx|pxd|pyi|pyd|so)$|\.cpython-[^/]*\.(?:so|pyd)$|\.cp\d+-[^/]*\.pyd$")

# Message normalization: memory addresses, file paths and numbers differ between two reports of
# the same bug, so they are removed before messages are compared. WORD picks the words left over.
ADDR = re.compile(r"0x[0-9a-fA-F]+")
MSG_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][\w.\-~]+){2,}")
NUM = re.compile(r"\b\d+(?:\.\d+)*\b")
WORD = re.compile(r"[a-z_][a-z0-9_]*")


@dataclass
class Frame:
    path: str
    func: str
    lineno: int | None = None
    module: str = ""
    kind: str = ""  # lib | stdlib | user, set by normalize()

    @property
    def func_short(self) -> str:
        # Drops old IPython argument lists ("f(x=1)" -> "f") and class prefixes
        # ("DataFrame.__getitem__" -> "__getitem__"); names like "<module>" are kept as they are.
        f = self.func.split("(", 1)[0].strip()
        return f.rsplit(".", 1)[-1] if f and not f.startswith("<") else f

    @property
    def key(self) -> str:
        """Normalized frame identity used for matching: module:function."""
        return f"{self.module}:{self.func_short}"

    @property
    def raw_key(self) -> str:
        """Frame identity without normalization (ablation): printed path:function."""
        return f"{self.path.lower()}:{self.func.strip()}"


@dataclass
class Segment:
    exc_type: str
    message: str
    frames: list[Frame] = field(default_factory=list)
    style: str = "python"  # python | ipython
    chained: str | None = None  # None | context | cause
    # raw is the original traceback text; it becomes the query in the evaluation and the demo examples.
    raw: str = ""

    @property
    def exc_short(self) -> str:
        return self.exc_type.rsplit(".", 1)[-1]

    def matched_frames(self) -> list[Frame]:
        """Frames used for similarity: library and stdlib frames, user code dropped."""
        return [f for f in self.frames if f.kind in ("lib", "stdlib")]

    def to_dict(self) -> dict:
        return {
            "exc_type": self.exc_type,
            "message": self.message,
            "style": self.style,
            "chained": self.chained,
            "raw": self.raw,
            "frames": [[f.path, f.func, f.lineno, f.module, f.kind] for f in self.frames],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        frames = [Frame(p, fn, ln, mod, kind) for p, fn, ln, mod, kind in d["frames"]]
        return cls(d["exc_type"], d["message"], frames, d["style"], d["chained"], d.get("raw", ""))


# --- extraction ----------------------------------------------------------------------------
def clean_lines(text: str) -> list[str]:
    # Unify line endings and decode HTML entities (&quot;, &gt; ...) that appear in issue bodies.
    text = html.unescape(text.replace("\r\n", "\n").replace("\r", "\n"))
    out = []
    for line in text.split("\n"):
        line = ANSI.sub("", line)
        line = QUOTE_PREFIX.sub("", line)
        out.append(line.rstrip().expandtabs(4))
    return out


# Cheap check before running the full parser.
def has_traceback(text: str) -> bool:
    return "Traceback (most recent call last)" in text


def _exception(s: str) -> tuple[str, str] | None:
    """Parse an exception line like 'KeyError: "a"' or 'pandas.errors.ParserError: ...'."""
    m = EXC_LINE.match(s)
    if not m:
        return None
    typ = m["type"]
    last = typ.rsplit(".", 1)[-1]
    # Exception classes start with a capital letter. A lowercase dotted name followed by a message
    # ("socket.timeout: timed out") is accepted too.
    if not (last[:1].isupper() or ("." in typ and m["msg"] is not None)):
        return None
    # First words of other traceback lines, which would otherwise look like exception names.
    if typ in ("File", "Traceback", "Cell", "Input", "During", "The"):
        return None
    return typ, (m["msg"] or "").strip()


def _read_message_tail(lines: list[str], j: int, msg: str) -> tuple[str, int]:
    """Exception messages can continue on following lines until a blank line."""
    extra = []
    k = j + 1
    # At most 3 continuation lines; stop at anything that starts a new block.
    while k < len(lines) and len(extra) < 3:
        s = lines[k].strip()
        if (not s or s in CHAIN or PY_HEADER.search(s) or IPY_HEADER.match(lines[k])
                or SEPARATOR.match(s) or s.startswith(("```", "~~~", "<"))):
            break
        extra.append(s)
        k += 1
    if extra:
        msg = (msg + " " + " ".join(extra)).strip()
    return msg, k


# Reads a CPython traceback starting at the header on line i. `last` is the kind of the previous
# line (header, file, code or blank) and `unknown` counts lines we could not classify; too many
# in a row end the block (for example prose after a truncated traceback). Returns the segment
# (or None) and the index of the first line after it.
def _parse_python(lines: list[str], i: int) -> tuple[Segment | None, int]:
    frames: list[Frame] = []
    exc = None
    file_indent = 0
    last = "header"
    unknown = 0
    j = i + 1
    while j < len(lines):
        line = lines[j]
        s = line.strip()
        m = PY_FILE.match(line)
        if m:
            frames.append(Frame(m["path"], (m["func"] or "").strip(), int(m["line"])))
            file_indent, last, unknown = len(m["indent"]), "file", 0
            j += 1
            continue
        if not s:
            if exc is None and frames and last == "blank":
                break  # two blank lines: traceback ended without an exception line
            last = "blank" if frames else last
            j += 1
            continue
        if CARET.match(s) or REPEAT.match(s):
            j += 1
            continue
        if s in CHAIN or PY_HEADER.search(s):
            break
        indent = len(line) - len(line.lstrip())
        parsed = _exception(s)
        # The line under a File line is the source excerpt, even when it looks like "Name: ...".
        if last == "file" and (indent > file_indent or parsed is None):
            last = "code"
            j += 1
            continue
        # An exception line ends the traceback; the message may continue on the next lines.
        if parsed and (frames or last == "header"):
            msg, j = _read_message_tail(lines, j, parsed[1])
            exc = parsed[0], msg
            break
        if last == "code" and indent > file_indent:
            j += 1  # multi-line code excerpt (Python 3.13)
            continue
        unknown += 1
        if unknown > 3:
            break
        j += 1
    if not frames and exc is None:
        return None, i + 1
    typ, msg = exc if exc else ("", "")
    seg = Segment(typ, msg, frames, "python", None, "\n".join(lines[i:j]))
    return seg, max(j, i + 1)


# Reads an IPython/Jupyter traceback. Frames are "Cell In[n]", "File path:N" or "path in func"
# lines, with numbered source lines in between. The header already names the exception type,
# which is used if the final exception line is missing.
def _parse_ipython(lines: list[str], i: int, header_type: str) -> tuple[Segment | None, int]:
    frames: list[Frame] = []
    exc = None
    unknown = 0
    j = i + 1
    while j < len(lines):
        s = lines[j].strip()
        if not s or SEPARATOR.match(s) or CARET.match(s):
            j += 1
            continue
        if s in CHAIN or PY_HEADER.search(s) or IPY_HEADER.match(lines[j]):
            break
        if IPY_CODE.match(s):
            j += 1
            continue
        m = IPY_CELL.match(s)
        if m:
            frames.append(Frame("<cell>", (m["func"] or "<module>").strip()))
            j, unknown = j + 1, 0
            continue
        m = IPY_FILE_NEW.match(s)
        if m:
            frames.append(Frame(m["path"].strip(), (m["func"] or "").strip(), int(m["line"])))
            j, unknown = j + 1, 0
            continue
        m = IPY_FILE_OLD.match(s)
        if m:
            frames.append(Frame(m["path"].strip(), m["func"].strip()))
            j, unknown = j + 1, 0
            continue
        parsed = _exception(s)
        # The exception line starts at column 0; indented lines are source code.
        if parsed and lines[j][:1] not in (" ", "\t"):
            msg, j = _read_message_tail(lines, j, parsed[1])
            exc = parsed[0], msg
            break
        unknown += 1
        if unknown > 6:
            break
        j += 1
    if not frames and exc is None:
        return None, i + 1
    typ, msg = exc if exc else (header_type, "")
    seg = Segment(typ, msg, frames, "ipython", None, "\n".join(lines[i:j]))
    return seg, max(j, i + 1)


def extract(text: str) -> list[Segment]:
    """All traceback segments in a piece of Markdown, in order, with chain links."""
    if not text or "Traceback (most recent call last)" not in text:
        return []
    lines = clean_lines(text)
    segments: list[Segment] = []
    # pending_chain remembers a "During handling ..." / "The above exception ..." sentence until the
    # next traceback header, whose segment it then marks as chained.
    pending_chain: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s in CHAIN:
            pending_chain = CHAIN[s]
            i += 1
            continue
        m = IPY_HEADER.match(line)
        if m:
            seg, i = _parse_ipython(lines, i, m["type"])
        elif PY_HEADER.search(line):
            seg, i = _parse_python(lines, i)
        else:
            # Other text breaks the chain, except dashed separator lines.
            if s:
                pending_chain = None if not s.startswith("-") else pending_chain
            i += 1
            continue
        if seg is not None:
            seg.chained = pending_chain
            segments.append(seg)
        pending_chain = None
    return _dedupe(segments)


# Drops exact repeats (same exception, message and frames) of a traceback within one text.
def _dedupe(segments: list[Segment]) -> list[Segment]:
    seen, out = set(), []
    for seg in segments:
        sig = (seg.exc_type, seg.message, tuple((f.path, f.func) for f in seg.frames))
        if sig not in seen:
            seen.add(sig)
            out.append(seg)
    return out


# --- normalization ------------------------------------------------------------------------
def _path_to_module(rel: str) -> str:
    # "pandas/core/frame.py" -> "pandas.core.frame"; a package's __init__.py maps to the package.
    rel = EXT.sub("", rel)
    parts = [p for p in rel.split("/") if p and p != "."]
    for k in range(len(parts) - 1, -1, -1):  # drop egg / wheel folders: x-1.0-py3.9.egg/pkg/...
        if parts[k].endswith((".egg", ".whl")) or ".egg-info" in parts[k]:
            parts = parts[k + 1:]
            break
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def module_from_path(path: str, known_packages: frozenset[str] = frozenset()) -> tuple[str, str]:
    """Map a printed frame path to (module, kind)."""
    # Turn Windows separators, including doubled backslashes from escaped strings, into "/".
    p = path.replace("\\\\", "/").replace("\\", "/").strip()
    m = FROZEN.match(p)
    if m:
        return m[1], "stdlib"
    m = SITE.search(p)  # before the "<...>" check: reporters redact paths as <...>/venv/...
    if m:
        return _path_to_module(m[1]), "lib"
    m = STDLIB.search(p) or WIN_STDLIB.match(p)
    if m:
        return _path_to_module(m[1]), "stdlib"
    if PSEUDO_FILE.match(p):  # <stdin>, <string>, <ipython-input-...>, <cell>
        return "", "user"
    parts = p.split("/")
    # Source checkouts (.../pandas/pandas/core/frame.py) and relative Cython paths
    # (pandas/_libs/testing.pyx): start the module at the last known package folder.
    for k in range(len(parts) - 2, -1, -1):
        if parts[k] in known_packages:
            return _path_to_module("/".join(parts[k:])), "lib"
    # Anything else is the reporter's own code; only the file name is kept.
    return _path_to_module(parts[-1]), "user"


# Fills in module and kind for every frame, in place.
def normalize(segments: list[Segment], known_packages: frozenset[str] = frozenset()) -> None:
    for seg in segments:
        for f in seg.frames:
            f.module, f.kind = module_from_path(f.path, known_packages)


def top_level_packages(segments: list[Segment]) -> Counter:
    """Count top-level package names of site-packages frames (used to build known_packages)."""
    c = Counter()
    for seg in segments:
        for f in seg.frames:
            m = SITE.search(f.path.replace("\\\\", "/").replace("\\", "/"))
            if m:
                top = _path_to_module(m[1]).split(".", 1)[0]
                if top and top.isidentifier():
                    c[top] += 1
    return c


# Words of an exception message. With normalize_values, addresses, paths and numbers are removed
# first, so "index 5 is out of bounds" and "index 12 is out of bounds" give the same words.
# One-letter words are dropped.
def message_tokens(message: str, normalize_values: bool = True) -> list[str]:
    s = message
    if normalize_values:
        s = ADDR.sub(" ", s)
        s = MSG_PATH.sub(" ", s)
        s = NUM.sub(" ", s)
    toks = WORD.findall(s.lower())
    return [t for t in toks if len(t) > 1]


def tb_tokens(segments: list[Segment], normalized: bool = True) -> list[str]:
    """Bag of tokens for traceback-aware BM25: exception types, message words, frames."""
    toks: list[str] = []
    for seg in segments:
        # Prefixes keep the token kinds apart: t: exception type, f: module:function frame, m: module.
        # Message words have no prefix.
        if seg.exc_type:
            toks.append("t:" + seg.exc_short.lower())
            if "." in seg.exc_type:
                toks.append("t:" + seg.exc_type.lower())
        toks.extend(message_tokens(seg.message, normalize_values=normalized))
        for f in seg.frames:
            # User-code frames are skipped: they differ between reporters and say little about the bug.
            if normalized:
                if f.kind in ("lib", "stdlib") and f.module:
                    toks.append("f:" + f.key.lower())
                    toks.append("m:" + f.module.lower())
            else:
                toks.append("f:" + f.raw_key)
    return toks
