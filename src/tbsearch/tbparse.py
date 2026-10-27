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
PY_HEADER = re.compile(r"Traceback \(most recent call last\):")
IPY_HEADER = re.compile(r"^\s*(?P<type>[A-Za-z_][\w.]*)\s{2,}Traceback \(most recent call last\)\s*$")
PY_FILE = re.compile(r'^(?P<indent>\s*)File "(?P<path>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>.+?))?\s*$')
IPY_FILE_NEW = re.compile(r"^File\s+(?P<path>.+?):(?P<line>\d+)(?:,\s+in\s+(?P<func>.+?))?\s*$")
IPY_CELL = re.compile(r"^(?:Cell|Input)\s+In\s*\[\s*\d*\s*\](?:,\s*line\s+\d+)?(?:,\s*in\s+(?P<func>.+?))?\s*$")
IPY_FILE_OLD = re.compile(r"^(?P<path><[^>]+>|\S.*?\.(?:py|pyx|pxd|so|pyd))\s+in\s+(?P<func>[^\s(]+)")
IPY_CODE = re.compile(r"^(?:-*>\s*)?\d+\s|^-+>")
SEPARATOR = re.compile(r"^-{10,}$")
CARET = re.compile(r"^[\s^~]+$")
REPEAT = re.compile(r"^\[Previous line repeated \d+ more times?\]$|^\.\.\.\s*<\d+ lines?>\s*\.\.\.$")
CHAIN = {
    "During handling of the above exception, another exception occurred:": "context",
    "The above exception was the direct cause of the following exception:": "cause",
}
EXC_LINE = re.compile(r"^(?P<type>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::\s*(?P<msg>.*))?$")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|(?<![\w\[])\[(?:\d{1,3};)*\d{1,3}m")
QUOTE_PREFIX = re.compile(r"^\s*(?:>\s?)+")

# --- path normalization ----------------------------------------------------------------
SITE = re.compile(r"(?:site|dist)-packages/(.+)$")
STDLIB = re.compile(r"/lib(?:64)?/(?:python|pypy)\d*(?:\.\d+)?t?/(?!site-packages/)(.+)$", re.I)
WIN_STDLIB = re.compile(r"^[A-Za-z]:/.*?/Lib/(?!site-packages/)(.+)$", re.I)
FROZEN = re.compile(r"^<frozen ([\w.]+)>$")
PSEUDO_FILE = re.compile(r"^<[^/]*>$")
EXT = re.compile(r"\.(?:py|pyx|pxd|pyi|pyd|so)$|\.cpython-[^/]*\.(?:so|pyd)$|\.cp\d+-[^/]*\.pyd$")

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
    text = html.unescape(text.replace("\r\n", "\n").replace("\r", "\n"))
    out = []
    for line in text.split("\n"):
        line = ANSI.sub("", line)
        line = QUOTE_PREFIX.sub("", line)
        out.append(line.rstrip().expandtabs(4))
    return out


def has_traceback(text: str) -> bool:
    return "Traceback (most recent call last)" in text


def _exception(s: str) -> tuple[str, str] | None:
    """Parse an exception line like 'KeyError: "a"' or 'pandas.errors.ParserError: ...'."""
    m = EXC_LINE.match(s)
    if not m:
        return None
    typ = m["type"]
    last = typ.rsplit(".", 1)[-1]
    if not (last[:1].isupper() or ("." in typ and m["msg"] is not None)):
        return None
    if typ in ("File", "Traceback", "Cell", "Input", "During", "The"):
        return None
    return typ, (m["msg"] or "").strip()


def _read_message_tail(lines: list[str], j: int, msg: str) -> tuple[str, int]:
    """Exception messages can continue on following lines until a blank line."""
    extra = []
    k = j + 1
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
        if last == "file" and (indent > file_indent or parsed is None):
            last = "code"
            j += 1
            continue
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
            if s:
                pending_chain = None if not s.startswith("-") else pending_chain
            i += 1
            continue
        if seg is not None:
            seg.chained = pending_chain
            segments.append(seg)
        pending_chain = None
    return _dedupe(segments)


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
    return _path_to_module(parts[-1]), "user"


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
        if seg.exc_type:
            toks.append("t:" + seg.exc_short.lower())
            if "." in seg.exc_type:
                toks.append("t:" + seg.exc_type.lower())
        toks.extend(message_tokens(seg.message, normalize_values=normalized))
        for f in seg.frames:
            if normalized:
                if f.kind in ("lib", "stdlib") and f.module:
                    toks.append("f:" + f.key.lower())
                    toks.append("m:" + f.module.lower())
            else:
                toks.append("f:" + f.raw_key)
    return toks
