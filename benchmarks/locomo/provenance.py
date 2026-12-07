"""Results-JSON provenance. Built from stubs in tests; no dataset download."""
from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

_PACKAGE_NAMES = ("numpy", "onnxruntime", "tokenizers")
_INPUT_IDS = ("locomo10", "bge-model", "bge-tokenizer")
_CODE_KNOBS = (
    "memory_max_recall", "memory_recall_chars", "seed_min", "research_min", "seed_cap",
    "hops", "decay", "idf_cutoff", "link_similarity", "related_min_weight",
    "tier_thresholds", "half_life_days", "recent_days", "intra_op_num_threads", "query_prefix",
)
_HEADLINE_KNOBS = ("k", "budget_chars", "touch", "query_prefix", "palace", "overflow")


def installed_versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in _PACKAGE_NAMES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def git_sha(root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False,
    )
    sha = (proc.stdout or "").strip()
    if proc.returncode != 0 or len(sha) < 7:
        raise SystemExit("git rev-parse HEAD failed")
    return sha


def provenance_dict(*, git_sha: str, python_version: str, packages: dict, input_hashes: dict,
                    intra_op_num_threads: int, config: dict, config_sha256: str) -> dict:
    """Return the provenance object, or raise if a required knob or hash is missing."""
    missing: list[str] = []
    if not git_sha:
        missing.append("git_sha")
    if not python_version:
        missing.append("python")
    if not config_sha256 or len(str(config_sha256)) != 64:
        missing.append("config_sha256")
    if intra_op_num_threads is None:
        missing.append("intra_op_num_threads")
    for name in _PACKAGE_NAMES:
        if name not in (packages or {}):
            missing.append(f"packages.{name}")
    for name in _INPUT_IDS:
        if not (input_hashes or {}).get(name):
            missing.append(f"input_hashes.{name}")
    headline = (config or {}).get("headline") or {}
    defaults = (config or {}).get("code_defaults") or {}
    for key in _HEADLINE_KNOBS:
        if key not in headline:
            missing.append(f"config.headline.{key}")
    for key in _CODE_KNOBS:
        if key not in defaults:
            missing.append(f"config.code_defaults.{key}")
    if missing:
        raise ValueError("provenance missing " + ", ".join(missing))
    return {
        "git_sha": git_sha,
        "python": python_version,
        "packages": {name: packages.get(name) for name in _PACKAGE_NAMES},
        "input_hashes": {name: input_hashes[name] for name in _INPUT_IDS},
        "intra_op_num_threads": int(intra_op_num_threads),
        "config": config,
        "config_sha256": config_sha256,
    }


def assemble_provenance(root: Path) -> dict:
    from benchmarks.locomo.pinned import load_inputs
    from benchmarks.locomo.protocol import load_protocol, protocol_sha256

    protocol = load_protocol()
    hashes = {item["id"]: item["sha256"] for item in load_inputs()["files"]}
    return provenance_dict(
        git_sha=git_sha(root),
        python_version=sys.version,
        packages=installed_versions(),
        input_hashes=hashes,
        intra_op_num_threads=int(protocol["code_defaults"]["intra_op_num_threads"]),
        config=protocol,
        config_sha256=protocol_sha256(),
    )
