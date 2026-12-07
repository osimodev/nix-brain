"""Embedding backends.

* :class:`Embedder`     - BAAI/bge-small-en-v1.5 (MIT) via onnxruntime. Recommended. ~2 ms per short query on CPU.
* :class:`HashEmbedder` - dependency-free feature-hashing embedder. Deterministic, no download. It matches on
  shared words (not meaning), so it is for tests, demos and CI only.

``make_embedder(root, cfg)`` picks one:

* ``cfg["embedder"] == "hash"``  -> HashEmbedder
* ``cfg["embedder"] == "bge"``   -> Embedder (raises if the model files are missing)
* unset / ``"auto"``             -> Embedder if the model directory exists, else HashEmbedder (with a warning)

Model directory: ``cfg["embed_model_dir"]``, else the ``NIX_BRAIN_MODEL_DIR`` environment variable, else
``<root>/models/bge-small-en-v1.5`` when that folder already holds the model files, else
``<checkout>/models/bge-small-en-v1.5`` (where ``scripts/download_model.py`` writes them).
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import warnings
from pathlib import Path

from .ranker_defaults import INTRA_OP_THREADS


class Embedder:
    """bge-small-en-v1.5 via onnxruntime (384 dimensions, unit-normalised)."""

    semantic = True

    def __init__(self, model_dir: Path, *, intra_op_num_threads: int = INTRA_OP_THREADS) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = __import__("numpy")
        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tok.enable_truncation(512)
        tok.enable_padding()
        self.tok = tok
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}
        self.lock = threading.Lock()
        self.dim = 384
        self.embed(["warm up"])

    def embed(self, texts: list[str]):
        np = self.np
        texts = [(t or " ")[:2000] for t in texts]
        with self.lock:
            enc = self.tok.encode_batch(texts)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            out = self.sess.run(None, feed)[0][:, 0]
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
        return out.astype(np.float32)


_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Feature-hashing bag-of-words embedder (unigrams + bigrams). Test/demo backend only."""

    semantic = False  # recall then relies on the keyword/graph legs only

    def __init__(self, dim: int = 384) -> None:
        self.np = __import__("numpy")
        self.dim = dim
        self.lock = threading.Lock()

    def _vec(self, text: str):
        np = self.np
        v = np.zeros(self.dim, dtype=np.float32)
        toks = _WORD.findall((text or "").lower())
        grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if h & (1 << 40) else -1.0
        return v

    def embed(self, texts: list[str]):
        np = self.np
        out = np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)
        out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
        return out.astype(np.float32)


# Checkout that contains this package. ``scripts/download_model.py`` writes the model here,
# while a NixMemory root is often a different folder (a temp dir, or ./my-agent).
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _has_model(path: Path) -> bool:
    return (path / "model.onnx").is_file() and (path / "tokenizer.json").is_file()


def model_dir_for(root: Path, cfg: dict) -> Path:
    explicit = cfg.get("embed_model_dir") or os.environ.get("NIX_BRAIN_MODEL_DIR")
    if explicit:
        return Path(explicit)
    primary = Path(root) / "models" / "bge-small-en-v1.5"
    if _has_model(primary):
        return primary
    checkout = _PACKAGE_ROOT / "models" / "bge-small-en-v1.5"
    if checkout.resolve() != primary.resolve() and _has_model(checkout):
        return checkout
    return primary


def make_embedder(root: Path, cfg: dict):
    choice = str(cfg.get("embedder", "auto")).lower()
    if choice == "hash":
        return HashEmbedder()
    d = model_dir_for(root, cfg)
    have = (d / "model.onnx").is_file() and (d / "tokenizer.json").is_file()
    threads = int(cfg.get("intra_op_num_threads", INTRA_OP_THREADS))
    if choice == "bge":
        return Embedder(d, intra_op_num_threads=threads)
    if have:
        return Embedder(d, intra_op_num_threads=threads)
    warnings.warn(
        f"bge-small model not found in {d}; falling back to the hash embedder (demo quality). "
        "Run scripts/download_model.py for real semantic recall.", stacklevel=2)
    return HashEmbedder()
