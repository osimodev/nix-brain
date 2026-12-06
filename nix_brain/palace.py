"""A 3-slot emoji memory palace for N.I.X.

Every personal memory sits in one room whose address is exactly three emojis, in this
fixed order: Subject + Emotion + Memory role. Each slot is chosen from a small closed
palette, so related memories collide on 2 of 3 slots and form real graph links.

Codes are stored and matched *without* U+FE0F / U+FE0E variation selectors. Display
forms (❤️, ⚖️, …) are rebuilt only for people and prompts.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable

# ---------------------------------------------------------------- palettes (display form, label)
# Slot 1 — Subject (who / what the memory is about)
_SUBJECT_DISP: tuple[tuple[str, str], ...] = (
    ("👨‍👧", "family"),
    ("🤝", "people/friends"),
    ("💼", "work/projects"),
    ("🧠", "ideas/philosophy"),
    ("📚", "research/science"),
    ("💪", "health/body"),
    ("🤖", "assistant/AI"),
    ("🏠", "daily life/home"),
    ("🎨", "creative/making"),
    ("🌍", "world/travel"),
)
# Slot 2 — Emotion (feeling / tone)
_EMOTION_DISP: tuple[tuple[str, str], ...] = (
    ("❤️", "warmth/love"),
    ("😂", "joy/humour"),
    ("😌", "calm/peace"),
    ("🔥", "drive/excitement"),
    ("🤔", "curiosity/wonder"),
    ("💡", "clarity/breakthrough"),
    ("😤", "frustration"),
    ("😰", "worry/stress"),
    ("😢", "sadness/grief"),
    ("😐", "neutral/factual"),
)
# Slot 3 — Memory role (what kind of memory it is)
_ROLE_DISP: tuple[tuple[str, str], ...] = (
    ("📖", "moment/story"),
    ("⚖️", "rule/decision"),
    ("🎯", "goal/plan"),
    ("🌱", "lesson/insight"),
    ("🧭", "core belief/value"),
    ("🔁", "habit/routine"),
    ("🏆", "milestone/win"),
    ("❓", "open question"),
)

VS = frozenset("\ufe0f\ufe0e")
_EMOJI_BASE = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\u2190-\u21FF"
    "\u3030\u303D\u3297\u3299\u00A9\u00AE]"
)
_MODS = VS | {chr(c) for c in range(0x1F3FB, 0x1F400)}


def strip_vs(text: str) -> str:
    return "".join(c for c in (text or "") if c not in VS)


def _index(pairs: tuple[tuple[str, str], ...]) -> dict[str, tuple[str, str]]:
    """normalised unit -> (display, label)."""
    out: dict[str, tuple[str, str]] = {}
    for disp, label in pairs:
        out[strip_vs(disp)] = (disp, label)
    return out


SUBJECT = _index(_SUBJECT_DISP)
EMOTION = _index(_EMOTION_DISP)
ROLE = _index(_ROLE_DISP)
PALETTE = (SUBJECT, EMOTION, ROLE)

# 2-of-3 graph synapses (derived at build time, not persisted)
PALACE_PAIR_W = 0.28
PALACE_FANOUT = 8


def emoji_units(text: str) -> list[tuple[int, int, str]]:
    """Split text into emoji graphemes: (start, end, normalised unit). ZWJ sequences stay one unit."""
    out, i, n = [], 0, len(text or "")
    while i < n:
        ch = text[i]
        if _EMOJI_BASE.match(ch):
            j = i + 1
            while j < n and (text[j] in _MODS or (text[j] == "\u200d" and j + 1 < n and _EMOJI_BASE.match(text[j + 1]))):
                j += 2 if text[j] == "\u200d" else 1
            unit = strip_vs(text[i:j])
            out.append((i, j, unit))
            i = j
        else:
            i += 1
    return out


def _three_units(code: str) -> tuple[str, str, str] | None:
    """First run of exactly-three (or the only three) emoji graphemes in `code`."""
    text = code or ""
    units = emoji_units(text)
    if not units:
        return None
    if len(units) == 3 and text[: units[0][0]].strip(" \t,;:|/-") == "" and text[units[-1][1]:].strip(" \t,;:|/-") == "":
        # allow only whitespace / light punctuation between the three
        a, b, c = units
        if text[a[1]:b[0]].strip(" \t,;:|/-") == "" and text[b[1]:c[0]].strip(" \t,;:|/-") == "":
            return (a[2], b[2], c[2])
    for k in range(len(units) - 2):
        a, b, c = units[k], units[k + 1], units[k + 2]
        if text[a[1]:b[0]].strip(" \t,;:|/-") == "" and text[b[1]:c[0]].strip(" \t,;:|/-") == "":
            return (a[2], b[2], c[2])
    return None


def normalize_code(code: str) -> str:
    """Canonical stored form (3 normalised units concatenated) or '' if not 3 emojis."""
    u = _three_units(code)
    return "".join(u) if u else ""


def validate_code(code: str) -> str:
    """Return the canonical stored code if it is one valid Subject+Emotion+Role triplet, else ''."""
    u = _three_units(code)
    if not u:
        return ""
    a, b, c = u
    if a in SUBJECT and b in EMOTION and c in ROLE:
        return a + b + c
    return ""


def slots(code: str) -> tuple[str, str, str] | None:
    """Normalised (subject, emotion, role) units, or None if the code is not a valid palace address."""
    v = validate_code(code)
    if not v:
        return None
    u = _three_units(v)
    return u


def display_code(code: str) -> str:
    """Pretty form with conventional variation selectors (❤️, ⚖️). Empty if invalid."""
    u = slots(code)
    if not u:
        return ""
    return SUBJECT[u[0]][0] + EMOTION[u[1]][0] + ROLE[u[2]][0]


def describe_code(code: str) -> str:
    """Human decoding, e.g. 'family · warmth/love · moment/story'."""
    u = slots(code)
    if not u:
        return ""
    return f"{SUBJECT[u[0]][1]} · {EMOTION[u[1]][1]} · {ROLE[u[2]][1]}"


def prompt_legend() -> str:
    """Compact legend for the memory-extraction prompt (and any place a model must pick a code)."""
    subj = " | ".join(f"{d} {lab}" for d, lab in _SUBJECT_DISP)
    emo = " | ".join(f"{d} {lab}" for d, lab in _EMOTION_DISP)
    role = " | ".join(f"{d} {lab}" for d, lab in _ROLE_DISP)
    return (
        "3-slot emoji palace: always exactly three emojis in this order, Subject + Emotion + Memory role, "
        "chosen from the fixed palettes below. Never invent other emojis, never swap the slot order, "
        "concatenate with no spaces (example: 👨‍👩‍👧❤️📖 = family · warmth/love · moment/story).\n"
        f"Subject: {subj}\n"
        f"Emotion: {emo}\n"
        f"Role: {role}"
    )


def prompt_summary() -> str:
    """Compact 3-line summary for the chat system prompt so the model reads codes the same way it writes them."""
    subj = ", ".join(f"{d} {lab}" for d, lab in _SUBJECT_DISP)
    emo = ", ".join(f"{d} {lab}" for d, lab in _EMOTION_DISP)
    role = ", ".join(f"{d} {lab}" for d, lab in _ROLE_DISP)
    return (
        "Personal memories live in a 3-slot emoji palace: Subject + Emotion + Memory role, always in that order, "
        "from a fixed palette (e.g. 👨‍👩‍👧❤️📖 means family · warmth/love · moment/story). "
        "If the user types or asks about a 3-emoji code, read it in that grammar and treat it as a direct memory cue.\n"
        f"Subject: {subj}. Emotion: {emo}.\n"
        f"Role: {role}."
    )


def is_research_memory(*, kind: str = "", source: str = "") -> bool:
    return (kind or "") == "research_fact" or (source or "") == "web"


def is_personal_memory(*, kind: str = "", source: str = "", test: int = 0, archived: int = 0) -> bool:
    if int(archived or 0) or int(test or 0):
        return False
    return not is_research_memory(kind=kind, source=source)



# ---------------------------------------------------------------- deterministic classifier (backfill + fallback)
# Generic keyword rules. Models normally supply the code; this only fills gaps and backfills.
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

_EMOTION_FROM_LABEL = {
    "affection": "❤️", "gratitude": "❤️", "love": "❤️",
    "joy": "😂", "humour": "😂", "amusement": "😂",
    "calm": "😌", "peace": "😌",
    "excitement": "🔥", "determination": "🔥", "pride": "🔥", "hope": "🔥",
    "curiosity": "🤔", "surprise": "🤔",
    "frustration": "😤", "anger": "😤", "disappointment": "😤",
    "worry": "😰",
    "sadness": "😢", "grief": "😢",
    "neutral": "😐",
}

_SUBJECT_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("👨‍👧", ("daughter", "son", "dad", "mum", "mom", "father", "mother", "wife", "husband", "sister", "brother",
              "family", "parent", "parents", "child", "children", "kids", "grandma", "grandpa", "uncle", "aunt")),
    ("🤖", ("assistant", "ai", "llm", "chatbot", "model", "memory", "personality")),
    ("💼", ("job", "career", "work", "project", "projects", "business", "client", "meeting", "company")),
    ("📚", ("research", "science", "paper", "study", "citation", "statistic")),
    ("💪", ("health", "gym", "run", "running", "sleep", "diet", "doctor", "fitness")),
    ("🌍", ("travel", "trip", "holiday", "flight", "country", "city", "abroad")),
    ("🎨", ("art", "music", "design", "photo", "draw", "paint", "write", "craft", "creative")),
    ("🧠", ("philosophy", "belief", "idea", "meaning", "theory", "truth")),
    ("🤝", ("friend", "friends", "mate", "colleague", "neighbour", "people")),
)
_ROLE_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("⚖️", ("rule", "always", "never", "must", "decided", "policy", "prefers")),
    ("🎯", ("plan", "plans", "goal", "wants to", "going to", "aims", "intends", "will ")),
    ("🏆", ("won", "achieved", "finished", "graduated", "promoted", "milestone", "completed")),
    ("🔁", ("every day", "every week", "daily", "weekly", "routine", "habit", "usually")),
    ("🌱", ("learned", "realised", "realized", "lesson", "discovered")),
    ("🧭", ("values", "believes", "principle")),
    ("❓", ("wonders", "unsure", "question", "wondering")),
)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower().replace("’", "'")))


def _blob(*parts: Any) -> str:
    return " ".join(str(p or "") for p in parts).lower().replace("’", "'")


def _subject(text: str, topics: str, kind: str, category: str, source: str) -> str:
    toks = _tokens(_blob(topics, text))
    for emoji, words in _SUBJECT_WORDS:
        if any(w in toks for w in words):
            return emoji
    if kind in ("core", "core_candidate"):
        return "🤖"
    return "🏠"


def _emotion_slot(emotion: str, text: str = "") -> str:
    return _EMOTION_FROM_LABEL.get((emotion or "neutral").strip().lower(), "😐")


def _role_slot(text: str, topics: str, kind: str, category: str, source: str) -> str:
    if kind in ("core", "core_candidate") or category:
        return "🧭" if category in ("identity", "values") else "⚖️"
    blob = _blob(topics, text) + " "
    for emoji, words in _ROLE_WORDS:
        if any(w in blob for w in words):
            return emoji
    return "📖"  # default: a reported fact or anecdote is a moment/story


def classify_personal_memory(
    text: str,
    topics: Any = None,
    emotion: str = "",
    kind: str = "fact",
    source: str = "",
    category: str = "",
) -> str:
    """Fast deterministic Subject+Emotion+Role code from existing fields. Always a valid palace code."""
    if isinstance(topics, (list, tuple)):
        topics_s = ", ".join(str(t) for t in topics)
    else:
        topics_s = str(topics or "")
    subj = strip_vs(_subject(text, topics_s, kind or "fact", category or "", source or ""))
    emo = strip_vs(_emotion_slot(emotion or "neutral", text or ""))
    role = strip_vs(_role_slot(text or "", topics_s, kind or "fact", category or "", source or ""))
    code = validate_code(subj + emo + role)
    return code or validate_code("🏠😐📖") or "🏠😐📖"


def assign_personal_emoji(
    raw: str = "",
    text: str = "",
    topics: Any = None,
    emotion: str = "",
    kind: str = "fact",
    source: str = "",
    category: str = "",
) -> str:
    """Validate a model- or user-supplied code; fall back to classify. Research facts stay untagged."""
    if is_research_memory(kind=kind, source=source):
        return ""
    for candidate in (raw, text):
        v = validate_code(candidate or "")
        if v:
            return v
    return classify_personal_memory(text, topics, emotion, kind, source, category)


def palace_pair_synapses(
    rows: Iterable[dict[str, Any]],
    *,
    weight: float = PALACE_PAIR_W,
    fanout: int = PALACE_FANOUT,
) -> list[tuple[int, int, float]]:
    """Undirected 2-of-3 shared-slot synapses between live personal memories.

    Bounded weight, capped fan-out per node, deterministic (sorted ids). Derived at
    graph-build time so they never accumulate in neuron_synapses.
    """
    items: list[tuple[int, tuple[str, str, str]]] = []
    for r in rows:
        if not is_personal_memory(kind=r.get("kind") or "fact", source=r.get("source") or "",
                                  test=int(r.get("test") or 0), archived=int(r.get("archived") or 0)):
            continue
        # Core personality already lives in the system prompt; skip so palace links
        # stay among recallable personal facts.
        if (r.get("kind") or "fact") in ("core", "core_candidate"):
            continue
        u = slots(r.get("emoji") or "")
        if not u:
            continue
        items.append((int(r["id"]), u))
    groups: dict[tuple, list[int]] = defaultdict(list)
    for mid, (a, b, c) in items:
        groups[(0, 1, a, b)].append(mid)
        groups[(0, 2, a, c)].append(mid)
        groups[(1, 2, b, c)].append(mid)
    fan: dict[int, int] = defaultdict(int)
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []
    for key in sorted(groups):
        mids = sorted(set(groups[key]))
        if len(mids) < 2:
            continue
        for i, a in enumerate(mids):
            if fan[a] >= fanout:
                continue
            for b in mids[i + 1 :]:
                if fan[a] >= fanout:
                    break
                if fan[b] >= fanout:
                    continue
                pair = (a, b) if a < b else (b, a)
                if pair in seen:
                    continue
                seen.add(pair)
                out.append((pair[0], pair[1], float(weight)))
                fan[a] += 1
                fan[b] += 1
    return out
