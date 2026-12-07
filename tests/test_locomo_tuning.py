"""The headline entry point refuses a sweep and names the disclosure."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_disclosure_names_the_frozen_knobs_and_the_config_hash():
    from benchmarks.locomo.protocol import protocol_sha256
    from benchmarks.locomo.run_locomo import DISCLOSURE, stamp_disclosure

    text = (ROOT / DISCLOSURE).read_text(encoding="utf-8")
    assert "no held-out split" in text
    assert "frozen" in text
    assert "No sweep" in text
    assert "private rerank" in text
    assert "different filename" in text
    report = stamp_disclosure({})
    assert report["disclosure"] == DISCLOSURE
    assert report["config_sha256"] == protocol_sha256()
    assert len(report["config_sha256"]) == 64


def test_headline_entry_point_refuses_sweep():
    from benchmarks.locomo.run_locomo import refuse_sweep

    refuse_sweep(False)
    try:
        refuse_sweep(True)
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("sweep was accepted")
    proc = subprocess.run(
        [sys.executable, "benchmarks/locomo/run_locomo.py", "--sweep", "--synthetic"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert "refuses --sweep" in proc.stderr or "refuses --sweep" in proc.stdout
