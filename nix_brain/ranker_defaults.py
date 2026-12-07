"""Literals the ranker uses when a config key is absent.

benchmarks/locomo/protocol.json repeats these values. A test fails when one
side changes without the other.
"""
from __future__ import annotations

DEFAULT_K = 7
DEFAULT_BUDGET = 5500
SEED_MIN = 0.58
RESEARCH_MIN = 0.62
SEED_CAP = 24
HOPS = 2
DECAY = 0.5
IDF_CUTOFF = 2.0
LINK_SIM = 0.72
# Same scale as the cosine weight stored on a related link. 0.80 is above this and expands.
RELATED_MIN_WEIGHT = LINK_SIM
RECENT_DAYS = 3
INTRA_OP_THREADS = 4
QUERY_PREFIX = ""
HALF_LIFE_DAYS = {
    "chat": 7.0,
    "import": 7.0,
    "file": 7.0,
    "taught": 60.0,
    "summary": 90.0,
    "web": 30.0,
}
TIER_THRESHOLDS = {
    "recent": 0.60,
    "working": 0.65,
    "long-term": 0.70,
    "core": 0.60,
}
