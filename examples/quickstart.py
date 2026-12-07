#!/usr/bin/env python3
"""Load the synthetic demo memories and ask a few questions.

    python examples/quickstart.py            # bge-small if ./models has it, else the demo hash embedder
    python examples/quickstart.py --hash     # force the dependency-free demo embedder
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nix_brain import NixMemory  # noqa: E402

data = json.loads((ROOT / "examples" / "synthetic_memories.json").read_text(encoding="utf-8"))
cfg = {"embedder": "hash"} if "--hash" in sys.argv else {}

with tempfile.TemporaryDirectory() as tmp:
    mem = NixMemory(Path(tmp), cfg)
    for m in data["memories"]:
        mem.add(m["text"], source="chat", topics=m["topics"], emotion=m["emotion"], created_at=m["created_at"])
    print(f"stored {mem.stats()['memories']} memories (embedder: {type(mem.embedder).__name__})\n")
    for q in data["questions"]:
        r = mem.recall(q["question"], touch=False)
        print("Q:", q["question"])
        for it in r["items"][:3]:
            print(f"   #{it['id']:<3} [{it.get('fired_by','')}] {it['text']}")
        if not r["items"]:
            print("   (nothing recalled)")
        print()
