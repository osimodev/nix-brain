"""Session dates, evidence ids, and restoring the evaluation clock. Synthetic strings only."""
from datetime import datetime, timezone

import pytest

from nix_brain import NixMemory
from nix_brain.embedder import HashEmbedder


def test_session_date_and_evidence_parsers_use_synthetic_strings():
    from benchmarks.locomo.run_locomo import parse_evidence, parse_session_dt

    parsed = parse_session_dt("1:00 pm on 2 May, 2024")
    assert parsed == datetime(2024, 5, 2, 13, 0, tzinfo=timezone.utc)
    morning = parse_session_dt("12:05 am on 9 December, 1999")
    assert (morning.hour, morning.minute, morning.day) == (0, 5, 9)
    with pytest.raises(ValueError):
        parse_session_dt("not a date")
    assert parse_evidence(["D1:2", "see D12:3 and D1:2"]) == ["D1:2", "D12:3"]
    assert parse_evidence(["D01:02"]) == ["D1:2"]


def test_unscored_counts_are_category_ids_only():
    from benchmarks.locomo.run_locomo import unscored_by_category

    counts = unscored_by_category([
        {"category": 1, "scored": False},
        {"category": 1, "scored": True, "hit": 1},
        {"category": 5, "scored": False},
    ])
    assert counts == {"1": 1, "5": 1}
    assert "question" not in repr(counts)


def test_clock_is_restored_after_a_failed_conversation(monkeypatch):
    import nix_brain.memory as memmod
    from benchmarks.locomo.run_locomo import run_conversation

    def boom(self, *args, **kwargs):
        raise RuntimeError("graph down")

    monkeypatch.setattr(NixMemory, "graph_recall", boom)
    original = memmod.now_dt
    item = {
        "sample_id": "synth-clock",
        "conversation": {
            "session_1_date_time": "1:00 pm on 2 May, 2024",
            "session_1": [
                {"speaker": "Alex", "dia_id": "D1:1", "text": "Alex left a brass key on the hook."},
                {"speaker": "Blair", "dia_id": "D1:1", "text": "Blair saw the same key."},
            ],
        },
        "qa": [{
            "question": "Where is the key?",
            "answer": "on the hook",
            "evidence": ["D1:1"],
            "category": 4,
        }],
    }
    cfg = {"embedder": "hash", "memory_mode": "vector", "memory_max_recall": 5, "touch": False}
    with pytest.raises(RuntimeError):
        run_conversation(memmod, item, cfg, HashEmbedder())
    assert memmod.now_dt is original


def test_duplicate_dialogue_ids_are_counted():
    import nix_brain.memory as memmod
    from benchmarks.locomo.run_locomo import run_conversation

    item = {
        "sample_id": "synth-dup",
        "conversation": {
            "session_1_date_time": "3:30 pm on 4 June, 2024",
            "session_1": [
                {"speaker": "Alex", "dia_id": "D2:4", "text": "Alex bought oats."},
                {"speaker": "Alex", "dia_id": "D2:4", "text": "Alex bought oats again."},
            ],
        },
        "qa": [{
            "question": "What did Alex buy?",
            "answer": "oats",
            "evidence": ["D9:9"],
            "category": 2,
        }],
    }
    cfg = {"embedder": "hash", "memory_mode": "vector", "memory_max_recall": 5, "touch": False}
    result = run_conversation(memmod, item, cfg, HashEmbedder())
    assert result["n_duplicate_dia"] == 1
    assert result["n_unscored"] == {"2": 1}
    assert "oats" not in repr(result["n_unscored"])
