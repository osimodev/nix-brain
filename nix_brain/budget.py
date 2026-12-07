"""One overflow rule for every recall arm: skip a too-long hit and keep filling."""
from __future__ import annotations


def keep_within_budget(used: int, size: int, cap: int) -> bool:
    """True when ``size`` still fits. A False result means skip this hit and continue."""
    return used + size <= cap
