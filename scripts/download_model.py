#!/usr/bin/env python3
"""Download BAAI/bge-small-en-v1.5 (MIT licence) ONNX + tokenizer into ./models/bge-small-en-v1.5."""
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/"
FILES = {"onnx/model.onnx": "model.onnx", "tokenizer.json": "tokenizer.json"}

dest = Path(sys.argv[1] if len(sys.argv) > 1 else "models/bge-small-en-v1.5")
dest.mkdir(parents=True, exist_ok=True)
for remote, local in FILES.items():
    out = dest / local
    if out.is_file() and out.stat().st_size > 0:
        print("have", out)
        continue
    print("downloading", remote, "->", out)
    urllib.request.urlretrieve(BASE + remote, out)
print("done:", dest)
