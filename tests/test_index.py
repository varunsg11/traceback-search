# Written with help from Claude (AI assistant).
import sys
import types

import numpy as np

from tbsearch import index


class FakeModel:
    calls = 0

    def __init__(self, name, device=None):
        pass

    def encode(self, texts, **kw):
        FakeModel.calls += 1
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)


def test_encode_resumable_skips_saved_chunks(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=FakeModel))
    monkeypatch.setattr(index, "DENSE_CHUNK", 2)
    ids = [f"a/b#{i}" for i in range(5)]
    texts = ["x" * i for i in range(5)]

    # Simulate an interrupted run: chunk 0 is on disk, the rest is not.
    parts = tmp_path / "dense_parts"
    parts.mkdir()
    index.encode_resumable(tmp_path, "m", ids, texts)  # full run, writes fingerprint
    FakeModel.calls = 0
    parts.mkdir()
    import hashlib
    (parts / "fingerprint.txt").write_text(
        hashlib.sha1("\n".join(["m", *ids]).encode("utf-8")).hexdigest())
    np.save(parts / "00000.npy", np.array([[0, 1], [1, 1]], dtype=np.float16))

    emb = index.encode_resumable(tmp_path, "m", ids, texts)
    assert emb.shape == (5, 2) and emb.dtype == np.float16
    assert FakeModel.calls == 2  # chunks 1 and 2 only
    assert not parts.exists()  # cleaned up after the final array is assembled

    # A different model must not reuse old parts.
    parts.mkdir()
    np.save(parts / "00000.npy", np.zeros((2, 2), dtype=np.float16))
    (parts / "fingerprint.txt").write_text("old")
    FakeModel.calls = 0
    index.encode_resumable(tmp_path, "m", ids, texts)
    assert FakeModel.calls == 3
