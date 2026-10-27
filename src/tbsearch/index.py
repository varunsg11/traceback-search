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

PASSAGE_CHARS = 2000


def passage_text(row: dict) -> str:
    return f"{row['title']}\n{row['body']}"[:PASSAGE_CHARS]


def build_index(name: str = "default", processed: Path = config.PROCESSED,
                dense_model: str | None = None, batch_size: int = 32, device: str | None = None) -> Path:
    out = config.INDEXES / name
    out.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(processed / "issues.jsonl"))
    if not rows:
        raise SystemExit(f"no issues in {processed / 'issues.jsonl'}; run `tbsearch build` first")
    known = json.loads((processed / "known_packages.json").read_text(encoding="utf-8"))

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

    def keys(normalized):
        for segs in segs_all:
            yield [k for s in segs for k in frame_keys(s, normalized)]

    idf = {"normalized": FrameIDF.fit(keys(True)).to_dict(),
           "raw": FrameIDF.fit(keys(False)).to_dict()}
    (out / "idf.json").write_text(json.dumps(idf), encoding="utf-8")

    if dense_model:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(dense_model, device=device)
        texts = ["passage: " + passage_text(r) for r in rows]
        emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)
        np.save(out / "dense.npy", emb.astype(np.float16))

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
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
