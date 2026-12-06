import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_dataset_is_well_formed():
    data = json.loads((ROOT / "examples" / "synthetic_memories.json").read_text(encoding="utf-8"))
    ids = {m["id"] for m in data["memories"]}
    assert len(ids) == len(data["memories"]) >= 30
    for q in data["questions"]:
        assert q["gold_ids"] and set(q["gold_ids"]) <= ids


def test_quickstart_runs_with_hash_embedder():
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "quickstart.py"), "--hash"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "Miso" in out.stdout
