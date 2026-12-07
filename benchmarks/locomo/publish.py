"""Check an aggregates-only LoCoMo artifact. Never edits the 6 Dec file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

FROZEN_NAME = "public_port_bge_2026-12-06.json"
FORBIDDEN = {
    "question", "questions", "answer", "answers", "evidence", "dialogue", "dialog",
    "gold", "gold_answer", "text", "dia_id", "speaker", "blip_caption", "conversation",
}
REQUIRED = (
    "soft", "strict", "f1", "category_5", "cosine_topk", "headline_ranker",
    "config_sha256", "input_hashes", "git_sha",
)


def check_public_artifact(report: dict) -> None:
    if not isinstance(report, dict):
        raise SystemExit("public artifact must be a JSON object")
    _reject_forbidden(report)
    missing = [key for key in REQUIRED if key not in report]
    if missing:
        raise SystemExit("public artifact missing " + ", ".join(missing))
    hashes = report["input_hashes"]
    if not isinstance(hashes, dict) or not hashes:
        raise SystemExit("input_hashes must name the pinned files")
    for key in ("locomo10", "bge-model", "bge-tokenizer"):
        if not hashes.get(key):
            raise SystemExit(f"input_hashes missing {key}")
    if not isinstance(report["category_5"], dict):
        raise SystemExit("category_5 must be its own object")
    if not isinstance(report["cosine_topk"], dict):
        raise SystemExit("cosine_topk must be its own object")


def _reject_forbidden(value, path: str = "") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in FORBIDDEN:
                raise SystemExit(f"forbidden field {path}.{key}".strip("."))
            _reject_forbidden(item, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden(item, path)


def summary_text(report: dict) -> str:
    """State the aggregate fields. Do not assign a leaderboard place."""
    return (
        f"Headline ranker {report.get('headline_ranker')}: "
        f"soft {report.get('soft')}, strict {report.get('strict')}, f1 {report.get('f1')}. "
        f"Category 5 is separate. Config {report.get('config_sha256')}."
    )


def write_public_artifact(report: dict, path: Path) -> None:
    path = Path(path)
    if path.name == FROZEN_NAME:
        raise SystemExit(f"refusing to edit {FROZEN_NAME}")
    check_public_artifact(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] != "check":
        raise SystemExit("usage: python benchmarks/locomo/publish.py check FILE")
    report = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    check_public_artifact(report)
    print(summary_text(report))


if __name__ == "__main__":
    main()
