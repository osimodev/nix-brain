"""Cosine top-k arm, visible graph failures, and the cosine-scale link gate."""
from datetime import datetime, timedelta, timezone

import pytest

from nix_brain import NixMemory
from nix_brain.embedder import HashEmbedder


def test_runner_names_cosine_and_tiered_arms():
    from benchmarks.locomo.run_locomo import MODES, recall_mode_for

    assert "cosine_topk" in MODES
    assert "vector" in MODES
    assert recall_mode_for("cosine_topk") == "cosine_topk"
    assert recall_mode_for("vector") == "vector"
    assert recall_mode_for("graph_palace") == "graph"


def test_cosine_topk_keeps_old_memory_the_tiered_arm_drops(tmp_path):
    from tests.test_locomo_protocol import _Scripted, _install

    old_cos = 0.66  # above the recent bar (0.60), below the long-term bar (0.70)
    new_cos = 0.62
    mapping = {
        "QUERY": [1.0, 0.0, 0.0],
        "OLD": [old_cos, (1 - old_cos ** 2) ** 0.5, 0.0],
        "NEW": [new_cos, 0.0, (1 - new_cos ** 2) ** 0.5],
    }
    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    _install(mem, _Scripted(mapping, 3))
    now = datetime.now(timezone.utc)
    old_id = mem.add("OLD brass compass", topics=["oldmem"],
                     created_at=(now - timedelta(days=400)).isoformat(timespec="seconds"))
    new_id = mem.add("NEW linen napkin", topics=["newmem"],
                     created_at=now.isoformat(timespec="seconds"))
    cosine = mem.recall("QUERY picnic", mode="cosine_topk", touch=False)
    tiered = mem.recall("QUERY picnic", mode="vector", touch=False)
    assert cosine["mode"] == "cosine_topk"
    assert cosine["items"][0]["id"] == old_id
    assert old_id not in [item["id"] for item in tiered["items"]]
    assert new_id in [item["id"] for item in tiered["items"]]
    assert all(item.get("tier") != "linked" for item in cosine["items"])


def test_graph_exception_is_not_reported_as_a_graph_hit(tmp_path, monkeypatch):
    def boom(self, *args, **kwargs):
        raise RuntimeError("graph down")

    monkeypatch.setattr(NixMemory, "graph_recall", boom)
    mem = NixMemory(tmp_path, {"embedder": "hash", "memory_mode": "vector"})
    text = "The user keeps a red kettle on the stove."
    mem.add(text, topics=["kettle"])
    failed = mem.recall(text, mode="graph", touch=False)
    assert failed["mode"] == "graph"
    assert failed["items"] == []
    assert "graph down" in failed["error"]
    vector = mem.recall(text, mode="vector", touch=False)
    assert vector["items"]
    assert vector["items"][0]["id"] not in [item["id"] for item in failed["items"]]


def test_runner_fails_the_conversation_when_graph_recall_throws(monkeypatch):
    import nix_brain.memory as memmod
    from benchmarks.locomo.run_locomo import abort_if_failed, run_conversation

    def boom(self, *args, **kwargs):
        raise RuntimeError("graph down")

    monkeypatch.setattr(NixMemory, "graph_recall", boom)
    item = {
        "sample_id": "synth-picnic",
        "conversation": {
            "speaker_a": "Alex",
            "speaker_b": "Blair",
            "session_1_date_time": "1:00 pm on 2 May, 2024",
            "session_1": [{
                "speaker": "Alex",
                "dia_id": "D1:1",
                "text": "Alex packed a red kettle for the picnic.",
            }],
        },
        "qa": [{
            "question": "What did Alex pack?",
            "answer": "a red kettle",
            "evidence": ["D1:1"],
            "category": 1,
        }],
    }
    cfg = {"embedder": "hash", "memory_mode": "vector", "memory_max_recall": 5, "touch": False}
    with pytest.raises(RuntimeError, match="graph recall failed"):
        run_conversation(memmod, item, cfg, HashEmbedder())
    with pytest.raises(SystemExit):
        abort_if_failed(True)
    assert abort_if_failed(False) is None
