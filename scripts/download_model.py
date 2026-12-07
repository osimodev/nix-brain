#!/usr/bin/env python3
"""Download pinned BAAI/bge-small-en-v1.5 (MIT) ONNX + tokenizer.

The commit URL, byte size and SHA-256 live in benchmarks/locomo/inputs.json.
A file that already exists is kept only when both the size and the hash match.
Anything else, including a non-empty partial file, is downloaded again into a
temporary file and replaces the destination only after the check passes.

    python scripts/download_model.py
    python scripts/download_model.py /path/to/bge-small-en-v1.5
    python scripts/download_model.py --verify FILE SHA256 BYTES
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.locomo.pinned import fetch_pinned, load_inputs, receipt_document, verify_file


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--verify"]:
        if len(argv) != 4:
            raise SystemExit("usage: download_model.py --verify PATH SHA256 BYTES")
        verify_file(Path(argv[1]), argv[2], int(argv[3]))
        return
    dest = Path(argv[0] if argv else ROOT / "models" / "bge-small-en-v1.5")
    got = []
    for spec in load_inputs()["files"]:
        if not str(spec["id"]).startswith("bge"):
            continue
        row = fetch_pinned(spec["url"], dest / spec["filename"], spec["sha256"], int(spec["bytes"]))
        row["id"] = spec["id"]
        row["filename"] = spec["filename"]
        got.append(row)
    if not got:
        raise SystemExit("inputs.json has no bge files")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "download-receipt.json").write_text(
        json.dumps(receipt_document(got), indent=2) + "\n", encoding="utf-8")
    print("done:", dest)


if __name__ == "__main__":
    main()
