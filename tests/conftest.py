import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nix_brain import NixMemory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO = json.loads((ROOT / "examples" / "synthetic_memories.json").read_text(encoding="utf-8"))["memories"]


@pytest.fixture()
def mem(tmp_path):
    m = NixMemory(tmp_path, {"embedder": "hash"})
    for x in DEMO:
        m.add(x["text"], source="chat", topics=x["topics"], emotion=x["emotion"], created_at=x["created_at"])
    return m
