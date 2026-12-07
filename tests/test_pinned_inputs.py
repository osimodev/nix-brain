"""Pinned LoCoMo and bge downloads: commit URLs, checksums, no partial-file cache hits."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = ROOT / "scripts" / "download_model.py"


def test_branch_urls_are_refused():
    from benchmarks.locomo.pinned import url_is_pinned

    assert url_is_pinned(
        "https://raw.githubusercontent.com/snap-research/locomo/"
        "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json"
    )
    assert url_is_pinned(
        "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/"
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx"
    )
    assert not url_is_pinned(
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
    )
    assert not url_is_pinned(
        "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main/tokenizer.json"
    )


def test_truncated_or_flipped_file_is_not_a_cache_hit(tmp_path):
    from benchmarks.locomo.pinned import fetch_pinned

    body = b"locomo-pin-body-not-dataset-text"
    digest = hashlib.sha256(body).hexdigest()
    url = (
        "https://example.invalid/repo/"
        "0123456789abcdef0123456789abcdef01234567/file.json"
    )
    dest = tmp_path / "file.json"
    dest.write_bytes(body[:8])  # non-empty partial already on disk
    calls = {"n": 0}

    def read_url(requested):
        calls["n"] += 1
        assert requested == url
        return body

    got = fetch_pinned(url, dest, digest, len(body), read_url=read_url)
    assert calls["n"] == 1
    assert got["cached"] is False
    assert got["sha256"] == digest
    assert dest.read_bytes() == body

    flipped = bytearray(body)
    flipped[0] ^= 0xFF
    dest.write_bytes(flipped)
    with pytest.raises(SystemExit) as exc:
        fetch_pinned(url, dest, digest, len(body), read_url=lambda _u: bytes(flipped))
    assert exc.value.code != 0
    assert dest.read_bytes() == bytes(flipped)  # failed download must not replace with a new partial

    dest.write_bytes(body[:4])
    with pytest.raises(SystemExit) as exc:
        fetch_pinned(url, dest, digest, len(body), read_url=lambda _u: body[:4])
    assert exc.value.code != 0


def test_good_download_prints_the_hash_and_receipt_has_no_dataset_text(tmp_path, capsys):
    from benchmarks.locomo.pinned import fetch_pinned, receipt_document

    body = b'{"speaker_a": "SHOULD NOT APPEAR IN THE RECEIPT", "text": "dialogue"}'
    digest = hashlib.sha256(body).hexdigest()
    url = (
        "https://example.invalid/repo/"
        "abcdefabcdefabcdefabcdefabcdefabcdefabcd/locomo10.json"
    )
    dest = tmp_path / "locomo10.json"
    got = fetch_pinned(url, dest, digest, len(body), read_url=lambda _u: body)
    printed = capsys.readouterr().out
    assert digest in printed
    receipt = receipt_document([got])
    blob = json.dumps(receipt)
    assert "SHOULD NOT APPEAR" not in blob
    assert "dialogue" not in blob
    assert receipt["files"][0]["sha256"] == digest
    assert receipt["files"][0]["bytes"] == len(body)
    assert set(receipt["files"][0]) <= {"id", "url", "sha256", "bytes", "filename"}


def test_repo_manifest_is_pinned_and_has_no_dataset_text():
    manifest = json.loads((ROOT / "benchmarks" / "locomo" / "inputs.json").read_text(encoding="utf-8"))
    blob = json.dumps(manifest)
    assert "speaker_a" not in blob and "dia_id" not in blob and "blip_caption" not in blob
    ids = {item["id"] for item in manifest["files"]}
    assert ids == {"locomo10", "bge-model", "bge-tokenizer"}
    from benchmarks.locomo.pinned import url_is_pinned

    for item in manifest["files"]:
        assert url_is_pinned(item["url"])
        assert len(item["sha256"]) == 64
        assert item["bytes"] > 0
    locomo = next(item for item in manifest["files"] if item["id"] == "locomo10")
    assert locomo["sha256"] == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
    assert locomo["bytes"] == 2805274
    assert "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376" in locomo["url"]


def test_verify_cli_exits_nonzero_on_a_bad_file_and_prints_hash_on_a_good_one(tmp_path):
    body = b"good-bytes"
    digest = hashlib.sha256(body).hexdigest()
    good = tmp_path / "good.bin"
    good.write_bytes(body)
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"good-byteZ")

    ok = subprocess.run(
        [sys.executable, str(DOWNLOAD), "--verify", str(good), digest, str(len(body))],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert ok.returncode == 0
    assert digest in ok.stdout

    flipped = subprocess.run(
        [sys.executable, str(DOWNLOAD), "--verify", str(bad), digest, str(len(body))],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert flipped.returncode != 0

    short = tmp_path / "short.bin"
    short.write_bytes(body[:3])
    truncated = subprocess.run(
        [sys.executable, str(DOWNLOAD), "--verify", str(short), digest, str(len(body))],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert truncated.returncode != 0
