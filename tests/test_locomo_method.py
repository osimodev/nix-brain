"""The method card is rendered from protocol.json."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "benchmarks" / "locomo" / "METHOD.md"


def test_method_card_matches_the_protocol_file():
    from benchmarks.locomo.method_card import render_method_card
    from benchmarks.locomo.protocol import load_protocol

    protocol = load_protocol()
    rendered = render_method_card(protocol)
    assert CARD.read_text(encoding="utf-8") == rendered
    assert "lossless turn index" in rendered
    assert "caption when one is present" in rendered
    assert "one hour after the last session" in rendered
    assert f"at most {protocol['code_defaults']['seed_cap']} personal memories" in rendered
    assert f"above seed_min {protocol['code_defaults']['seed_min']}" in rendered
    assert f"IDF under {protocol['code_defaults']['idf_cutoff']}" in rendered
    assert "bge query prefix is empty" in rendered
    assert "touch is false" in rendered
    assert "Palace is off unless the arm name says palace" in rendered
    assert "Category 5 is reported and is not inside the compared answer score" in rendered
    assert "Retrieval Hit@5 from December 2026 is not this score" in rendered
    assert "no consolidate step and no extractor" in rendered
    assert "0.80 expands" in rendered
    assert "leaderboard place" in rendered
    drifted = json_copy(protocol)
    drifted["code_defaults"]["seed_min"] = 0.99
    assert "seed_min 0.99" in render_method_card(drifted)
    assert "seed_min 0.99" not in rendered


def json_copy(value):
    import json
    return json.loads(json.dumps(value))
