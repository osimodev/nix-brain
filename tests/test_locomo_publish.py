"""The public artifact checker allows aggregates and rejects question text."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _good() -> dict:
    return {
        "soft": 0.5,
        "strict": 0.25,
        "f1": 0.2222222222222222,
        "category_5": {"n": 1, "soft": 0.0, "strict": 0.0, "f1": 0.0},
        "cosine_topk": {"hit_at_5": 40.0},
        "headline_ranker": "graph",
        "config_sha256": "a" * 64,
        "input_hashes": {
            "locomo10": "b" * 64,
            "bge-model": "c" * 64,
            "bge-tokenizer": "d" * 64,
        },
        "git_sha": "abc1234",
    }


def test_checker_rejects_a_question_field_and_accepts_aggregates(tmp_path):
    from benchmarks.locomo.publish import (
        FROZEN_NAME, check_public_artifact, summary_text, write_public_artifact,
    )

    good = _good()
    check_public_artifact(good)
    text = summary_text(good)
    assert "leaderboard" not in text.lower()
    assert "graph" in text and "0.5" in text

    bad = dict(good)
    bad["question"] = "What did someone say in a conversation?"
    with pytest.raises(SystemExit):
        check_public_artifact(bad)

    nested = json.loads(json.dumps(good))
    nested["category_5"]["gold"] = "a secret answer"
    with pytest.raises(SystemExit):
        check_public_artifact(nested)

    frozen = tmp_path / FROZEN_NAME
    with pytest.raises(SystemExit):
        write_public_artifact(good, frozen)
    assert not frozen.exists()

    dest = tmp_path / "public_aggregates.json"
    write_public_artifact(good, dest)
    saved = json.loads(dest.read_text(encoding="utf-8"))
    check_public_artifact(saved)
    assert "question" not in json.dumps(saved)


def test_method_card_documents_the_check_command():
    card = (ROOT / "benchmarks" / "locomo" / "METHOD.md").read_text(encoding="utf-8")
    assert "python benchmarks/locomo/run_locomo.py" in card
    assert "python benchmarks/locomo/publish.py check FILE" in card
    assert "not an edit of the 6 Dec JSON" in card
