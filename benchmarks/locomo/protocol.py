"""Load the frozen LoCoMo headline config. Unknown keys are rejected."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "protocol.json"

_TOP = {"name", "headline", "code_defaults", "models"}
_MODELS = {"reader", "judge", "temperature"}
_HEADLINE = {"k", "budget_chars", "touch", "query_prefix", "palace", "overflow"}
_DEFAULTS = {
    "memory_max_recall", "memory_recall_chars", "seed_min", "research_min", "seed_cap",
    "hops", "decay", "idf_cutoff", "link_similarity", "related_min_weight",
    "tier_thresholds", "half_life_days", "recent_days", "intra_op_num_threads", "query_prefix",
}
_TIERS = {"recent", "working", "long-term", "core"}
_HALFLIFE = {"chat", "import", "file", "taught", "summary", "web"}


def _exact(got: dict, expected: set[str], label: str) -> None:
    extra = set(got) - expected
    missing = expected - set(got)
    if extra or missing:
        raise SystemExit(f"unlabeled protocol {label}: extra={sorted(extra)} missing={sorted(missing)}")


def load_protocol(path: Path | None = None) -> dict:
    path = Path(path) if path else PROTOCOL_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("protocol.json must be an object")
    _exact(data, _TOP, "top-level keys")
    _exact(data["headline"], _HEADLINE, "headline keys")
    _exact(data["code_defaults"], _DEFAULTS, "code_defaults keys")
    _exact(data["code_defaults"]["tier_thresholds"], _TIERS, "tier_thresholds")
    _exact(data["code_defaults"]["half_life_days"], _HALFLIFE, "half_life_days")
    _exact(data["models"], _MODELS, "models")
    if data["models"]["temperature"] != 0:
        raise SystemExit("reader and judge temperature must be 0")
    headline = data["headline"]
    if headline["query_prefix"] != "":
        raise SystemExit("non-empty query_prefix cannot be the headline entry point")
    if headline["touch"] is not False:
        raise SystemExit("headline touch must be false")
    if headline["palace"] is not False:
        raise SystemExit("headline palace must be false; palace is a named arm")
    if headline["overflow"] != "skip-and-continue":
        raise SystemExit("headline overflow must be skip-and-continue")
    if int(headline["k"]) <= 0 or int(headline["budget_chars"]) <= 0:
        raise SystemExit("headline k and budget_chars must be positive")
    return data


def protocol_sha256(path: Path | None = None) -> str:
    path = Path(path) if path else PROTOCOL_PATH
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cfg_from_protocol(protocol: dict, *, embedder: str) -> dict:
    """Map the frozen file onto the cfg NixMemory actually reads."""
    if protocol["headline"]["query_prefix"] != "":
        raise SystemExit("non-empty query_prefix cannot be the headline entry point")
    headline = protocol["headline"]
    defaults = protocol["code_defaults"]
    tiers = defaults["tier_thresholds"]
    return {
        "embedder": embedder,
        "memory_mode": "vector",
        "memory_max_recall": int(headline["k"]),
        "memory_recall_chars": int(headline["budget_chars"]),
        "touch": False,
        "query_prefix": "",
        "seed_min": float(defaults["seed_min"]),
        "research_min": float(defaults["research_min"]),
        "seed_cap": int(defaults["seed_cap"]),
        "hops": int(defaults["hops"]),
        "decay": float(defaults["decay"]),
        "idf_cutoff": float(defaults["idf_cutoff"]),
        "memory_link_sim": float(defaults["link_similarity"]),
        "memory_related_min_weight": float(defaults["related_min_weight"]),
        "memory_th_recent": float(tiers["recent"]),
        "memory_th_working": float(tiers["working"]),
        "memory_th_long": float(tiers["long-term"]),
        "memory_th_core": float(tiers["core"]),
        "memory_recent_days": int(defaults["recent_days"]),
        "intra_op_num_threads": int(defaults["intra_op_num_threads"]),
    }
