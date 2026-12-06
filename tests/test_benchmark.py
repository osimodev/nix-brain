import json
from pathlib import Path

from nix_brain import NixMemory

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_hit_rate_with_hash_embedder(tmp_path):
    """Smoke-level regression guard on the tiny synthetic set (keyword/graph legs only)."""
    data = json.loads((ROOT / "examples" / "synthetic_memories.json").read_text(encoding="utf-8"))
    m = NixMemory(tmp_path, {"embedder": "hash"})
    for x in data["memories"]:
        m.add(x["text"], source="chat", topics=x["topics"], emotion=x["emotion"], created_at=x["created_at"])
    hits = 0
    for q in data["questions"]:
        got = {it["id"] for it in m.recall(q["question"], touch=False)["items"][:5]}
        hits += bool(got & set(q["gold_ids"]))
    assert hits >= 7, f"only {hits}/{len(data['questions'])} synthetic questions hit"
