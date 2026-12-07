"""Frozen ranker config, shared k and budget, and results provenance. No LoCoMo text."""
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nix_brain import NixMemory
from nix_brain.brain import NeuronGraph
from nix_brain.embedder import Embedder, HashEmbedder
from nix_brain.ranker_defaults import (
    HALF_LIFE_DAYS, RELATED_MIN_WEIGHT, TIER_THRESHOLDS,
)

ROOT = Path(__file__).resolve().parents[1]


def _protocol():
    from benchmarks.locomo.protocol import load_protocol
    return load_protocol()


def test_code_defaults_match_the_protocol_file():
    protocol = _protocol()
    defaults = protocol["code_defaults"]
    params = inspect.signature(NeuronGraph.recall).parameters
    assert params["seed_min"].default == defaults["seed_min"]
    assert params["hops"].default == defaults["hops"]
    assert params["decay"].default == defaults["decay"]
    assert params["k"].default == defaults["memory_max_recall"]
    assert params["budget"].default == defaults["memory_recall_chars"]
    assert params["idf_cutoff"].default == defaults["idf_cutoff"]
    assert params["seed_cap"].default == defaults["seed_cap"]
    assert params["research_min"].default == defaults["research_min"]
    assert HALF_LIFE_DAYS == defaults["half_life_days"]
    assert TIER_THRESHOLDS == defaults["tier_thresholds"]
    assert RELATED_MIN_WEIGHT == defaults["related_min_weight"]
    assert inspect.signature(Embedder.__init__).parameters["intra_op_num_threads"].default == defaults["intra_op_num_threads"]
    assert defaults["query_prefix"] == ""
    assert protocol["headline"]["k"] == 5
    assert protocol["headline"]["query_prefix"] == ""
    assert protocol["headline"]["touch"] is False
    assert protocol["headline"]["overflow"] == "skip-and-continue"


def test_unlabeled_override_and_nonempty_prefix_are_rejected(tmp_path):
    from benchmarks.locomo.protocol import PROTOCOL_PATH, load_protocol

    raw = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    extra = dict(raw)
    extra["secret_tune"] = 1
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_protocol(path)

    prefixed = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    prefixed["headline"]["query_prefix"] = "Represent this sentence for searching relevant passages: "
    path.write_text(json.dumps(prefixed), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_protocol(path)


def test_headline_cfg_uses_one_k_and_echoes_the_file_hash():
    from benchmarks.locomo.protocol import cfg_from_protocol, load_protocol, protocol_sha256

    protocol = load_protocol()
    cfg = cfg_from_protocol(protocol, embedder="hash")
    assert cfg["memory_max_recall"] == protocol["headline"]["k"]
    assert cfg["memory_recall_chars"] == protocol["headline"]["budget_chars"]
    assert cfg["touch"] is False
    assert cfg["query_prefix"] == ""
    assert cfg["seed_min"] == protocol["code_defaults"]["seed_min"]
    digest = protocol_sha256()
    assert digest == __import__("hashlib").sha256(
        (ROOT / "benchmarks" / "locomo" / "protocol.json").read_bytes()
    ).hexdigest()


def test_provenance_schema_rejects_a_missing_knob():
    from benchmarks.locomo.provenance import assemble_provenance, provenance_dict

    protocol = _protocol()
    good = provenance_dict(
        git_sha="abc1234",
        python_version="3.12.0",
        packages={"numpy": "1", "onnxruntime": None, "tokenizers": None},
        input_hashes={"locomo10": "a" * 64, "bge-model": "b" * 64, "bge-tokenizer": "c" * 64},
        intra_op_num_threads=4,
        config=protocol,
        config_sha256="d" * 64,
    )
    for key in ("git_sha", "python", "packages", "input_hashes", "intra_op_num_threads", "config", "config_sha256"):
        assert key in good
    assert "seed_min" in good["config"]["code_defaults"]
    broken = json.loads(json.dumps(protocol))
    del broken["code_defaults"]["seed_min"]
    with pytest.raises(ValueError):
        provenance_dict(
            git_sha="abc1234", python_version="3.12.0",
            packages=good["packages"], input_hashes=good["input_hashes"],
            intra_op_num_threads=4, config=broken, config_sha256="d" * 64,
        )

    live = assemble_provenance(ROOT)
    assert live["config_sha256"] == __import__("hashlib").sha256(
        (ROOT / "benchmarks" / "locomo" / "protocol.json").read_bytes()
    ).hexdigest()
    assert live["input_hashes"]["locomo10"].startswith("79fa87e9")
    assert live["git_sha"]


def test_query_prefix_default_is_empty(tmp_path):
    class Capture(HashEmbedder):
        def embed(self, texts):
            self.last = list(texts)
            return super().embed(texts)

    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    mem.embedder = Capture()
    mem.add("The user keeps a red kettle on the stove.", topics=["kettle"])
    mem.recall("where is the kettle", mode="vector", touch=False)
    assert mem.embedder.last == ["where is the kettle"]


def test_graph_recall_passes_the_protocol_seed_min(tmp_path, monkeypatch):
    seen = {}

    def fake(self, qv, message, **kwargs):
        seen.update(kwargs)
        return {"items": [], "ms": 0.0, "fired": 0, "graph": self.graph()}

    monkeypatch.setattr(NeuronGraph, "recall", fake)
    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    mem.add("The user keeps a red kettle on the stove.", topics=["kettle"])
    mem.recall("kettle", mode="graph", touch=False)
    assert seen["seed_min"] == _protocol()["code_defaults"]["seed_min"]
    assert seen["hops"] == _protocol()["code_defaults"]["hops"]
    assert seen["decay"] == _protocol()["code_defaults"]["decay"]
    assert seen["idf_cutoff"] == _protocol()["code_defaults"]["idf_cutoff"]


class _Scripted:
    semantic = True

    def __init__(self, mapping, dim):
        import numpy as np
        self.np = np
        self.dim = dim
        self.mapping = mapping

    def embed(self, texts):
        rows = []
        for text in texts:
            key = next(name for name in self.mapping if text.startswith(name))
            vec = self.np.array(self.mapping[key], dtype=self.np.float32)
            rows.append(vec / (self.np.linalg.norm(vec) + 1e-9))
        return self.np.stack(rows)


def _install(mem, embedder):
    mem.embedder = embedder
    mem.np = embedder.np


def test_both_arms_skip_a_long_hit_and_keep_the_later_id(tmp_path):
    mapping = {
        "QUERY": [1.0, 0.0, 0.0, 0.0],
        "LONG": [0.95, 0.3122, 0.0, 0.0],
        "SHORT": [0.80, 0.0, 0.60, 0.0],
    }
    mem = NixMemory(tmp_path, {
        "embedder": "hash", "memory_mode": "vector",
        "memory_recall_chars": 400, "memory_max_recall": 5,
    })
    _install(mem, _Scripted(mapping, 4))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    long_id = mem.add("LONG " + ("abcd " * 400), topics=["longmem"], created_at=now)
    short_id = mem.add("SHORT pine marker", topics=["shortmem"], created_at=now)
    for mode in ("vector", "graph"):
        out = mem.recall("QUERY picnic", mode=mode, touch=False)
        ids = [item["id"] for item in out["items"]]
        assert short_id in ids, mode
        assert long_id not in ids, mode


def test_unset_k_is_the_same_fallback_on_vector_and_graph(tmp_path):
    dim = 9
    mapping = {"QONLY": [1.0] + [0.0] * (dim - 1)}
    ortho = (1 - 0.75 ** 2) ** 0.5
    for i in range(8):
        vec = [0.0] * dim
        vec[0] = 0.75
        vec[i + 1] = ortho
        mapping[f"M{i} "] = vec
    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    _install(mem, _Scripted(mapping, dim))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for i in range(8):
        mem.add(f"M{i} token{i}aaaa", topics=[f"solo{i}"], created_at=now)
    counts = {}
    for mode in ("vector", "graph"):
        out = mem.recall("QONLY", mode=mode, touch=False)
        counts[mode] = len(out["items"])
    assert counts["vector"] == counts["graph"] == 7


def test_related_weight_uses_the_cosine_scale(tmp_path):
    """Stored related weights are cosines. 0.80 expands; 0.50 stays under the 0.72 cutoff."""
    from benchmarks.locomo.protocol import load_protocol

    assert RELATED_MIN_WEIGHT == 0.72
    assert load_protocol()["code_defaults"]["related_min_weight"] == RELATED_MIN_WEIGHT
    mapping = {
        "QUERY": [1.0, 0.0, 0.0, 0.0],
        "ANCHOR": [0.95, 0.3122, 0.0, 0.0],
        "KEEP": [0.0, 1.0, 0.0, 0.0],
        "DROP": [0.0, 0.0, 1.0, 0.0],
    }
    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    _install(mem, _Scripted(mapping, 4))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    anchor = mem.add("ANCHOR kettle", topics=["anchor"], created_at=now)
    keep = mem.add("KEEP xylophone", topics=["keep"], created_at=now)
    drop = mem.add("DROP marigold", topics=["drop"], created_at=now)
    with mem.lock:
        mem._link(anchor, keep, "related", 0.80)
        mem._link(anchor, drop, "related", 0.50)
        mem.db.commit()
    ids = [item["id"] for item in mem.recall("QUERY kettle", mode="vector", touch=False)["items"]]
    assert keep in ids
    assert drop not in ids
