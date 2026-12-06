"""Memory hygiene: strict save filter and stale-memory keyword gists.

* is_chatter(user_text)   - deterministic: casual chatter ("hello", "haha okay", "night night") is never
                            sent to the extractor at all.
* junk_reason(fact)       - deterministic filter on extracted candidate facts (and used to flag old junk).
* keyword_gist(text, idf) - deterministic keyword squeeze to ~20% of the length. Whole words only, in their
                            original order; numbers and names are kept first. No abbreviations, no first letters.
"""
from __future__ import annotations

import re

from .palace import prompt_legend

CHATTER_WORDS = set("""
hi hey hello hiya yo oi morning mornin evening afternoon night nite nighty gn goodnight good gd
thanks thank thx ty cheers ta you u ok okay k kk cool nice great brilliant lovely sweet awesome
lol lmao haha hahaha hahahaha hehe ha hah heh yes yeah yep yup ya no nah nope sure right alright
bye see ya later soon love too me wow omg hmm hmmm mm ah ahh oh ohh ooh aw aww
mate bro brother man buddy pal dude then so well just again x xx xxx
sleep tight sweet dreams take care talk tomorrow catch speak
""".split())

STRICT_EXTRACT_SYSTEM = """You keep the long-term memory of a personal AI assistant. Read the exchange and save ONLY lasting things about the user:
- permanent facts about their life, people, pets, work, health, places and possessions
- stable preferences, opinions and values they state themselves
- real events, plans or decisions that will still matter next month
- instructions about how the assistant should talk or behave
NEVER save: greetings, thanks, goodnights, laughter, small talk, compliments, questions the user asked, the time or date, a mood of the moment, the exact words or phrases they used, or anything the assistant said or did.
Most exchanges contain nothing worth saving. Then reply {"memories":[]}.
At most 2 memories. Each is one short standalone sentence in third person starting with "The user".
For each give: topics (1-3 short lowercase nouns), emotion (one of: joy, excitement, pride, affection, gratitude, hope, curiosity, humour, calm, neutral, determination, surprise, frustration, worry, sadness, anger, disappointment), valence (-1..1), intensity (0..1), why (one short sentence), same_as (id of the EXISTING memory it repeats, else null).
If they set a rule for the assistant's behaviour also add "behaviour": true, "category" (identity, relationship, style, values or trait) and "rule" (first person, max 20 words).
Also assign a 3-emoji palace code as "emoji" for each saved personal memory, using this grammar:
""" + prompt_legend() + """
Reply with JSON only: {"memories":[{"fact":"...","topics":["..."],"emotion":"...","valence":0.0,"intensity":0.0,"why":"...","same_as":null,"emoji":"👨‍👧❤️📖"}]}"""

_JUNK = [
    (re.compile(r"^the user (?:asked|wondered|queried)(?: the assistant| it)?(?: about| for| if| whether| what| how| why| when| where| who| which| a question)\b", re.I), "question only"),
    (re.compile(r"^the user (?:asked|wanted to know)(?: the assistant)? (?:what time|the time|the date|what day)", re.I), "time question"),
    (re.compile(r"\b(?:what time it is|the current time)\b", re.I), "time question"),
    (re.compile(r"^the user (?:used|said|typed|wrote) the (?:phrase|term|word|words|expression|emoji|emojis)\b", re.I), "wording only"),
    (re.compile(r"^the user (?:greeted|thanked|laughed|wished|waved|said (?:hello|hi|hey|goodnight|good night|good morning|thanks|thank you|bye|haha|okay|ok)\b)", re.I), "chatter"),
    (re.compile(r"^the user (?:acknowledged|complimented|praised) the assistant", re.I), "chatter"),
    (re.compile(r"^the user expressed (?:sadness|happiness|amusement|laughter|joy|surprise) by (?:saying|typing|sending)", re.I), "mood of the moment"),
    (re.compile(r"\b(?:at|around) \d{1,2}:\d{2} on \w+|\bshortly after\b|\bjust now\b|\bright now\b", re.I), "only true for this minute"),
    (re.compile(r"^(?:the assistant|i)\b", re.I), "not about the user"),
    (re.compile(r"^\s*(?:\d+\.|[-*•])\s|\*\*", re.I), "list or formatting, not a fact"),
]


def is_chatter(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    words = re.findall(r"[a-z']+", t)
    if not words:
        return True  # only emoji / punctuation
    if len(words) > 8:
        return False
    return all(w.strip("'") in CHATTER_WORDS or re.fullmatch(r"(?:ha)+h?|(?:he)+|x+|o+k+|lo+l|m+|h+m+", w) for w in words)


def junk_reason(fact: str) -> str:
    f = re.sub(r"\s+", " ", (fact or "").strip())
    if len(f.split()) < 5:
        return "too short"
    for rx, why in _JUNK:
        if rx.search(f):
            return why
    return ""


_TOK = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-.%/]*[A-Za-z0-9%]|[A-Za-z0-9]")
_WEAK = set("""also often may might could would possibly potentially recently especially particularly
various several different certain including involved using based such like well rather whereas while
plays play played role key important help helps helped make makes made show shows showed suggest suggests
suggesting indicate indicates indicating""".split())


def keyword_gist(text: str, idf: dict[str, float], *, ratio: float = 0.2, min_chars: int = 50,
                 stop: set[str] | None = None, topics: str = "") -> str:
    """Keep the most telling whole words (topic words, names/acronyms, numbers, rare words, the subject at
    the start) until ~ratio of the length, then print them in their original order."""
    stop = stop or set()
    text = re.sub(r"\s+", " ", (text or "").strip())
    target = max(min_chars, int(len(text) * ratio))
    topic_words = set(re.findall(r"[a-z0-9]+", (topics or "").lower()))
    toks = [(m.start(), m.group(0)) for m in _TOK.finditer(text)]
    seen, scored = set(), []
    for k, (pos, tok) in enumerate(toks):
        tok = tok.strip(".")
        low = tok.lower()
        if low in stop or low in _WEAK or (len(low) < 3 and not low.isdigit()) or low in seen:
            continue
        seen.add(low)
        score = min(idf.get(low, 5.0), 5.0)
        if low in topic_words or any(p in topic_words for p in low.split("-")):
            score += 3.0
        if any(ch.isdigit() for ch in tok):
            score += 3.0
        if (tok[0].isupper() and k > 0) or (tok.isupper() and len(tok) > 1):
            score += 2.0
        if k < 6:
            score += 1.5  # the subject of the sentence
        if low.endswith("ly"):
            score -= 3.0
        scored.append((score, pos, tok))
    scored.sort(key=lambda x: -x[0])
    keep, used = [], 0
    for score, pos, tok in scored:
        if used + len(tok) + 1 > target and keep:
            break
        keep.append((pos, tok))
        used += len(tok) + 1
    keep.sort()
    return " ".join(t for _p, t in keep)
