"""Build the retrieval indexes from data/processed/issues.jsonl.

Writes to indexes/<name>/:
  meta.jsonl       one row per indexed issue (id, repo, number, title, url, state, created_at)
  bm25_raw/        BM25 over the raw title + body words (the plain keyword baseline)
  bm25_tb/         BM25 over normalized traceback tokens (exception types, message words, frames)
  segments.pkl     parsed tracebacks per issue, for reranking
  idf.json         frame IDF (normalized keys) and raw-path IDF (normalization ablation)
  dense.npy        optional E5 embeddings of "passage: title + body", L2-normalized, float16
  config.json      build settings, including known_packages for query normalization
"""
# Written with help from Claude (AI assistant).
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config, tbparse
from .bm25 import BM25, tokenize
from .corpus import read_jsonl
from .similarity import FrameIDF, frame_keys

# E5 sees only the first 2,000 characters of title + body (the model reads at most 512 tokens).
PASSAGE_CHARS = 2000
DENSE_CHUNK = 2048  # documents per saved chunk of embeddings (about 5 minutes on a laptop CPU)


# The text E5 embeds for one issue. Search uses the same 2,000-character cut on the query side.
def passage_text(row: dict) -> str:
    return f"{row['title']}\n{row['body']}"[:PASSAGE_CHARS]


def encode_resumable(out: Path, model_name: str, ids: list[str], texts: list[str],
                     batch_size: int = 32, device: str | None = None) -> np.ndarray:
    """E5 embeddings (float16), encoded in chunks saved under out/dense_parts/.

    On a laptop CPU the full corpus takes hours, so a rerun skips chunks already on disk. The
    parts are reused only if the model and the document ids are the same as before.
    """
    import hashlib
    import shutil

    from sentence_transformers import SentenceTransformer

    parts = out / "dense_parts"
    # The fingerprint ties saved chunks to this model and this exact list of documents; if either
    # changed, the old chunks are deleted.
    fingerprint = hashlib.sha1("\n".join([model_name, *ids]).encode("utf-8")).hexdigest()
    fp_path = parts / "fingerprint.txt"
    if parts.exists() and (not fp_path.exists() or fp_path.read_text() != fingerprint):
        shutil.rmtree(parts)
    parts.mkdir(exist_ok=True)
    fp_path.write_text(fingerprint)

    model = SentenceTransformer(model_name, device=device)
    chunks = []
    starts = range(0, len(texts), DENSE_CHUNK)
    for i in tqdm(starts, desc="dense chunks", unit="chunk"):
        path = parts / f"{i // DENSE_CHUNK:05d}.npy"
        if not path.exists():
            emb = model.encode(texts[i:i + DENSE_CHUNK], batch_size=batch_size,
                               normalize_embeddings=True, convert_to_numpy=True)
            np.save(path, emb.astype(np.float16))
        chunks.append(np.load(path))
    # All chunks are done: join them and delete the temporary folder.
    emb = np.concatenate(chunks)
    shutil.rmtree(parts)
    return emb


def build_index(name: str = "default", processed: Path = config.PROCESSED,
                dense_model: str | None = None, batch_size: int = 32, device: str | None = None) -> Path:
    """Build every index under indexes/<name>/ (see the module docstring) and return that folder."""
    out = config.INDEXES / name
    out.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(processed / "issues.jsonl"))
    if not rows:
        raise SystemExit(f"no issues in {processed / 'issues.jsonl'}; run `tbsearch build` first")
    known = json.loads((processed / "known_packages.json").read_text(encoding="utf-8"))

    # One pass collects what every index needs in the same document order, so row i of every index
    # is the same issue.
    meta, raw_docs, tb_docs, segs_all = [], [], [], []
    for r in tqdm(rows, desc="tokenize", unit="issue"):
        segs = [tbparse.Segment.from_dict(s) for s in r["segments"]]
        meta.append({k: r[k] for k in ("id", "repo", "number", "title", "url", "state",
                                       "state_reason", "created_at")} | {"has_tb": bool(segs)})
        raw_docs.append(tokenize(f"{r['title']}\n{r['body']}"))
        tb_docs.append(tbparse.tb_tokens(segs))
        segs_all.append(segs)

    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    BM25().fit(raw_docs).save(out / "bm25_raw")
    BM25().fit(tb_docs).save(out / "bm25_tb")
    with open(out / "segments.pkl", "wb") as f:
        pickle.dump([[s.to_dict() for s in segs] for segs in segs_all], f)

    # Frame keys per document for the IDF tables: module:function keys (normalized) and printed
    # path:function keys (raw), the latter for the normalization ablation.
    def keys(normalized):
        for segs in segs_all:
            yield [k for s in segs for k in frame_keys(s, normalized)]

    idf = {"normalized": FrameIDF.fit(keys(True)).to_dict(),
           "raw": FrameIDF.fit(keys(False)).to_dict()}
    (out / "idf.json").write_text(json.dumps(idf), encoding="utf-8")

    # Dense embeddings are optional (--no-dense); without them search skips the E5 ranking.
    if dense_model:
        emb = encode_resumable(out, dense_model, [r["id"] for r in rows],
                               ["passage: " + passage_text(r) for r in rows], batch_size, device)
        np.save(out / "dense.npy", emb)

    # known_packages is saved so query tracebacks are normalized with the same package list.
    cfg = {"n_docs": len(rows), "dense_model": dense_model, "known_packages": known,
           "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "processed": str(processed)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out


def main(args) -> None:
    dense = None if args.no_dense else args.dense_model
    out = build_index(args.name, dense_model=dense, batch_size=args.batch_size, device=args.device)
    print(f"index written to {out}")


def add_arguments(p) -> None:
    p.add_argument("--name", default="default", help="index folder name under indexes/")
    p.add_argument("--dense-model", default=config.DEFAULT_DENSE_MODEL,
                   help="sentence-transformers model (e.g. intfloat/e5-small-v2 on a laptop)")
    p.add_argument("--no-dense", action="store_true", help="skip dense embeddings")
    p.add_argument("--batch-size", type=int, default=32, help="E5 encoding batch size")
    p.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
