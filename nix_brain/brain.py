"""Neuron-graph recall for N.I.X. (Neural Index eXperience). See docs/DESIGN.md.

Neurons  = memories in nix_brain.db (facts, research facts, taught, notes, summaries) + one concept
           neuron per topic tag. Core personality is NOT recalled here (it is in the system prompt).
Synapses = existing `links` (related / same_topic / chain / evidence) + memory<->concept edges +
           learned edges in `neuron_synapses` (Hebbian co-recall, emoji).
Recall   = seed by meaning (embedding) + rare shared words + concept names + 3-emoji codes ->
           spread activation 2 hops with decay and fan-out -> lateral inhibition (floor, near-duplicate
           suppression, research cap) -> top-k inside the character budget.
Learning = Hebbian w += eta*(1-w) for neurons that fired into the prompt together; nightly sleep()
           (called from NixMemory.consolidate) decays unused learned synapses, prunes weak ones and
           merges near-duplicate neurons.
Pure Python + numpy + SQLite. No services, no LLM calls. Built from NixMemory's own row cache.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

from .budget import keep_within_budget
from .ranker_defaults import (
    DECAY, DEFAULT_BUDGET, DEFAULT_K, HOPS, IDF_CUTOFF, RESEARCH_MIN, SEED_CAP, SEED_MIN,
)

CONCEPT_BASE = -1  # concept neuron ids are negative so they never collide with memory ids

GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS neuron_synapses (
  a INTEGER NOT NULL, b INTEGER NOT NULL, w REAL NOT NULL, kind TEXT DEFAULT 'hebbian',
  fires INTEGER DEFAULT 0, created_at TEXT, last_fired TEXT, PRIMARY KEY (a, b)
);
CREATE INDEX IF NOT EXISTS neuron_syn_b ON neuron_synapses(b);
CREATE TABLE IF NOT EXISTS recall_shadow (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, test INTEGER, mode TEXT, message TEXT,
  old_ids TEXT, new_ids TEXT, overlap INTEGER, old_chars INTEGER, new_chars INTEGER,
  embed_ms REAL, old_ms REAL, new_ms REAL, new_detail TEXT
);
"""

LINK_W = {"chain": 1.0, "evidence": 0.8, "same_topic": 0.35}

# ---------------------------------------------------------------- emoji codes
_EMOJI_BASE = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\u2190-\u21FF\u3030\u303D\u3297\u3299\u00A9\u00AE]"
)
_MODS = {"\ufe0f", "\ufe0e", "\u20e3"} | {chr(c) for c in range(0x1F3FB, 0x1F400)}


def emoji_units(text: str) -> list[tuple[int, int, str]]:
    """Split text into emoji graphemes: (start, end, normalised unit). ZWJ sequences stay one unit."""
    out, i, n = [], 0, len(text or "")
    while i < n:
        ch = text[i]
        if _EMOJI_BASE.match(ch):
            j = i + 1
            while j < n and (text[j] in _MODS or (text[j] == "\u200d" and j + 1 < n and _EMOJI_BASE.match(text[j + 1]))):
                j += 2 if text[j] == "\u200d" else 1
            unit = "".join(c for c in text[i:j] if c not in ("\ufe0f", "\ufe0e"))
            out.append((i, j, unit))
            i = j
        else:
            i += 1
    return out


def emoji_codes(text: str) -> list[str]:
    """All 3-emoji codes in a text: three emoji in a row (spaces allowed between them)."""
    units = emoji_units(text or "")
    codes = []
    for k in range(len(units) - 2):
        a, b, c = units[k], units[k + 1], units[k + 2]
        if text[a[1]:b[0]].strip() == "" and text[b[1]:c[0]].strip() == "":
            codes.append(a[2] + b[2] + c[2])
    return codes


def first_emoji_code(text: str) -> str:
    c = emoji_codes(text)
    return c[0] if c else ""


# ---------------------------------------------------------------- graph

# Conservative English plural→singular so query words like "dogs" hit the
# memory/topic token "dog". Irregulars and look-alike plurals are left alone.
_IRREGULAR_PLURALS = {
    "children": "child", "men": "man", "women": "woman", "people": "person",
    "feet": "foot", "teeth": "tooth", "mice": "mouse", "geese": "goose",
    "lives": "life", "wives": "wife", "knives": "knife", "leaves": "leaf",
    "selves": "self", "theses": "thesis", "analyses": "analysis",
}
_NO_STEM = {
    "always", "analysis", "basis", "business", "chaos", "crisis", "does",
    "emphasis", "has", "his", "is", "lens", "less", "means", "news", "perhaps",
    "plus", "series", "species", "success", "thanks", "this", "thus",
    "towards", "was", "yes", "yours", "ours", "theirs", "across",
}


def stem_token(w: str) -> str:
    """Lowercased conservative plural stem. 'dogs' → 'dog', 'memories' → 'memory'."""
    w = (w or "").lower()
    if not w:
        return w
    if w in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[w]
    if w in _NO_STEM or len(w) < 4:
        return w
    if w.endswith("ies") and len(w) >= 5 and w[-4] not in "aeiou":
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def word_tokens(text: str, stop: set[str] | None = None) -> set[str]:
    """Tokenise text into stemmed content words, dropping stop words before and after stemming."""
    out: set[str] = set()
    for w in re.findall(r"[a-z][a-z0-9'-]{2,}", (text or "").lower()):
        if stop and w in stop:
            continue
        if w.endswith("'s"):
            w = w[:-2]
        elif "'" in w:
            w = w.replace("'", "")
        if len(w) < 3:
            continue
        s = stem_token(w)
        if stop and s in stop:
            continue
        if len(s) >= 3:
            out.add(s)
    return out


class _Graph:
    __slots__ = ("version", "ids", "pos", "mat", "rows", "kind", "test", "strength", "words", "topic_sets",
                 "idf", "inv", "adj", "concept_words", "concept_inv", "emoji", "built_ms", "n_syn")


class NeuronGraph:
    def __init__(self, mem) -> None:
        self.mem = mem
        self.g: _Graph | None = None
        self._build_lock = threading.Lock()
        with mem.lock:
            mem.db.executescript(GRAPH_SCHEMA)
            mem.db.commit()

    # .......................................................... build
    def _words(self, text: str) -> set[str]:
        from .memory import STOP
        return word_tokens(text, STOP)

    def build(self) -> _Graph:
        from .memory import norm_topics
        t0 = time.perf_counter()
        mem = self.mem
        for _try in range(3):
            mem._load_cache()
            rows, mat, version = mem._rows, mem._mat, mem._cache_version
            if mat is not None and len(rows) == mat.shape[0]:
                break
        g = _Graph()
        g.version = version
        g.rows = rows
        g.mat = mat
        g.ids = [int(r["id"]) for r in rows]
        g.pos = {mid: i for i, mid in enumerate(g.ids)}
        g.kind = [(r.get("kind") or "fact") for r in rows]
        g.test = [int(r.get("test") or 0) for r in rows]
        g.strength = [float(r.get("strength") or 1.0) for r in rows]
        g.words = [self._words(r.get("text") or "") | self._words(r.get("topics") or "") for r in rows]
        # Whole topic names (not every incidental token in a long tag like "grave goods").
        g.topic_sets = []
        for r in rows:
            sets: list[set[str]] = []
            for t in norm_topics(r.get("topics") or ""):
                if t in ("research", "web", "chat"):
                    continue
                ts = self._words(t)
                if ts:
                    sets.append(ts)
            g.topic_sets.append(sets)
        df: dict[str, int] = defaultdict(int)
        g.inv = defaultdict(list)
        for i, ws in enumerate(g.words):
            for w in ws:
                df[w] += 1
                g.inv[w].append(i)
        N = max(1, len(rows))
        g.idf = {w: math.log(N / c) for w, c in df.items()}
        adj: dict[int, dict[int, float]] = defaultdict(dict)

        def add(a: int, b: int, w: float) -> None:
            if a == b or w <= 0:
                return
            if w > adj[a].get(b, 0.0):
                adj[a][b] = w
                adj[b][a] = w

        # concept neurons from topic tags
        concept_id: dict[str, int] = {}
        for i, r in enumerate(rows):
            if g.kind[i] in ("core", "core_candidate"):
                continue
            for t in norm_topics(r.get("topics") or ""):
                if t in ("research", "web", "chat"):
                    continue
                cid = concept_id.setdefault(t, CONCEPT_BASE - len(concept_id))
                add(g.ids[i], cid, 0.6)
        g.concept_words = {cid: {stem_token(w) for w in re.findall(r"[a-z0-9]+", name) if stem_token(w)}
                           for name, cid in concept_id.items()}
        g.concept_inv = defaultdict(list)
        for cid, ws in g.concept_words.items():
            for w in ws:
                g.concept_inv[w].append(cid)
        live = set(g.ids)
        with mem.lock:
            links = mem.db.execute("SELECT from_id,to_id,type,weight FROM links").fetchall()
            syn = mem.db.execute("SELECT a,b,w FROM neuron_synapses").fetchall()
        for l in links:
            a, b = int(l["from_id"]), int(l["to_id"])
            if a in live and b in live:
                typ = l["type"]
                w = min(1.0, float(l["weight"] or 0) / 1.6) if typ == "related" else LINK_W.get(typ, 0.0)
                add(a, b, w)
        for s in syn:
            a, b = int(s["a"]), int(s["b"])
            if a in live and b in live:
                add(a, b, min(1.0, float(s["w"])))
        # 2-of-3 emoji-palace synapses (derived from current codes; not persisted)
        from .palace import palace_pair_synapses
        for a, b, w in palace_pair_synapses(rows):
            add(a, b, w)
        g.adj = {k: list(v.items()) for k, v in adj.items()}
        g.n_syn = sum(len(v) for v in adj.values()) // 2
        g.emoji = defaultdict(list)
        for i, r in enumerate(rows):
            code = (r.get("emoji") or "").strip().replace("\ufe0f", "").replace("\ufe0e", "")
            if code:
                g.emoji[code].append(i)
        g.built_ms = (time.perf_counter() - t0) * 1000
        self.g = g
        return g

    def stale(self) -> bool:
        return self.g is None or self.g.version != self.mem._version

    def warm(self) -> bool:
        """Rebuild if memory changed (called from the background manager loop so chat recall stays warm)."""
        if not self.stale():
            return False
        if not self._build_lock.acquire(blocking=False):
            return False
        try:
            if self.stale():
                self.build()
                return True
            return False
        finally:
            self._build_lock.release()

    def graph(self) -> _Graph:
        if self.g is None:
            with self._build_lock:
                if self.g is None:
                    self.build()
        # if memory changed, serve the slightly stale graph now; the manager loop (process_cheap -> warm)
        # rebuilds it within ~2 s, off the chat path, so a rebuild never competes with a reply
        return self.g

    # .......................................................... recall ("a thought")
    def recall(self, qv, message: str, *, test: bool = False, exclude_ids=(), k: int = DEFAULT_K,
               hops: int = HOPS, decay: float = DECAY, budget: int = DEFAULT_BUDGET, max_research: int = 2,
               use_embed: bool = True, seed_min: float = SEED_MIN, research_min: float = RESEARCH_MIN,
               idf_cutoff: float = IDF_CUTOFF, seed_cap: int = SEED_CAP) -> dict[str, Any]:
        t0 = time.perf_counter()
        g = self.graph()
        np = self.mem.np
        T = 1 if test else 0
        excl = set(int(x) for x in exclude_ids)
        qw = self._words(message)
        act: dict[int, float] = defaultdict(float)
        why: dict[int, str] = {}
        sims = g.mat @ qv if (use_embed and len(g.ids)) else None
        lex: dict[int, float] = defaultdict(float)
        for w in qw:
            idf = g.idf.get(w, 0.0)
            if idf < idf_cutoff:  # common words (memory, user, ...) carry no signal
                continue
            for i in g.inv.get(w, ()):
                lex[i] += idf

        def eligible(i: int) -> bool:
            return g.test[i] == T and g.kind[i] not in ("core", "core_candidate") and g.ids[i] not in excl

        # 1a) meaning seeds: personal and research pools seeded separately so research can't drown the user's memories
        if sims is not None:
            order = np.argsort(-sims)[:600]
            pers, res = [], []
            for i in order:
                i = int(i)
                if not eligible(i):
                    continue
                if g.kind[i] == "research_fact":
                    if len(res) < 4:
                        res.append(i)
                elif len(pers) < seed_cap:
                    pers.append(i)
                if len(pers) >= seed_cap and len(res) >= 4:
                    break
            for i in pers + res:
                s = float(sims[i])
                if s < (research_min if g.kind[i] == "research_fact" else seed_min):
                    continue
                nid = g.ids[i]
                act[nid] = (s - 0.5) * 2 + min(0.4, 0.04 * lex.get(i, 0.0))
                why[nid] = f"meaning {s:.2f}"
        # 1b) keyword seeds: rare shared words (works with embeddings off too)
        kw = sorted(((v, i) for i, v in lex.items() if eligible(i)), reverse=True)[:6]
        for v, i in kw:
            # With embeddings on, a body-text overlap needs two rare shared words ("mate" alone
            # is not a topic). A single rare word is enough when it is a complete topic tag
            # ("dog" / "dogs"), not a stray token from "hot dog stand".
            need, nwords = (7.0, 2) if sims is not None else (5.0, 1)
            topic_hit = any(ts <= qw for ts in g.topic_sets[i] if ts)
            if topic_hit and v >= 5.0:
                pass
            elif v < need or len(qw & g.words[i]) < nwords:
                continue
            nid = g.ids[i]
            act[nid] += min(0.5, 0.05 * v)
            why.setdefault(nid, f"words {v:.1f}")
        # 1c) concept neurons named in the message
        cand_c = set()
        for w in qw:
            cand_c.update(g.concept_inv.get(w, ()))
        for cid in cand_c:
            ws = g.concept_words[cid]
            extra = {stem_token(w) for w in re.findall(r"[a-z0-9]+", (message or "").lower())}
            if ws and ws <= (qw | extra):
                act[cid] += 0.8
                # Rare concept named in the query: seed tagged memories directly. Concept fan-out
                # can otherwise dilute the spread below the 0.2 spread-only floor (e.g. a test-pool
                # neighbour on the same topic). Common tags (idf < 2) still only spread.
                cid_idf = min((g.idf.get(w, 0.0) for w in ws), default=0.0)
                if cid_idf >= idf_cutoff:
                    for nid, _w in g.adj.get(cid, ()):
                        i = g.pos.get(nid)
                        if i is None or not eligible(i):
                            continue
                        act[nid] += 0.5
                        why.setdefault(nid, "topic " + " ".join(sorted(ws)))
        # 1d) 3-emoji codes are direct triggers
        forced = []
        for code in emoji_codes(message or ""):
            for i in g.emoji.get(code, ()):
                if eligible(i):
                    nid = g.ids[i]
                    act[nid] += 1.5
                    why[nid] = f"emoji {code}"
                    forced.append(nid)
        seed = set(act)
        # 2) spreading activation (truncated personalised PageRank)
        frontier = dict(act)
        for _ in range(hops):
            nxt: dict[int, float] = defaultdict(float)
            for nid, a in frontier.items():
                nb = g.adj.get(nid)
                if not nb or a < 0.05:
                    continue
                fan = len(nb) if nid < 0 else math.sqrt(len(nb))
                f = decay * a / fan
                for j, w in nb:
                    nxt[j] += f * w
            for j, a in nxt.items():
                act[j] += a
            frontier = nxt
        # 3) output with lateral inhibition
        cand = []
        for nid, a in act.items():
            if nid < 0:
                continue
            i = g.pos.get(nid)
            if i is None or not eligible(i):
                continue
            cand.append((a * (0.8 + 0.2 * math.tanh(g.strength[i])), nid, i))
        cand.sort(reverse=True)
        top = cand[0][0] if cand else 0.0
        floor = max(0.12, 0.25 * top)
        out, used, nres, chosen = [], 0, 0, []
        forced_set = set(forced)
        for score, nid, i in cand:
            if score < floor and nid not in forced_set:
                continue
            if nid not in seed and nid not in forced_set and score < 0.2:
                continue  # spread-only neurons need a real push to speak
            if g.kind[i] == "research_fact" and nres >= max_research and nid not in forced_set:
                continue
            v = g.mat[i]
            if any(float(v @ c) > 0.92 for c in chosen):
                continue
            ln = len(g.rows[i].get("text") or "") + 80
            if not keep_within_budget(used, ln, budget):
                continue
            out.append({"id": nid, "i": i, "kind": g.kind[i], "score": round(score, 3),
                        "seeded": nid in seed, "why": why.get(nid, "spread"),
                        "sim": round(float(sims[i]), 3) if sims is not None else None})
            chosen.append(v)
            used += ln
            nres += g.kind[i] == "research_fact"
            if len(out) >= k:
                break
        return {"items": out, "ms": (time.perf_counter() - t0) * 1000,
                "fired": sum(1 for a in act.values() if a >= 0.05), "graph_version": g.version, "graph": g}

    # .......................................................... plasticity
    def hebbian(self, ids, eta: float = 0.1, at: str = "") -> int:
        ids = sorted({int(x) for x in ids if int(x) > 0})[:8]
        n = 0
        with self.mem.lock:
            for x, a in enumerate(ids):
                for b in ids[x + 1:]:
                    self.mem.db.execute(
                        "INSERT INTO neuron_synapses(a,b,w,kind,fires,created_at,last_fired) VALUES(?,?,?,?,1,?,?) "
                        "ON CONFLICT(a,b) DO UPDATE SET w=w+?*(1-w), fires=fires+1, last_fired=?",
                        (a, b, eta, "hebbian", at, at, eta, at))
                    n += 1
            self.mem.db.commit()
        return n

    def sleep(self, at: datetime, days_since: float, *, merge_kinds=("research_fact",), merge_sim: float = 0.97,
              max_merges: int = 40) -> dict[str, Any]:
        """Nightly: learned synapses not fired for 7 days fade (w*0.98/day), weak ones are pruned,
        and near-duplicate neurons merge (newer archived into older; never deleted)."""
        from .memory import iso
        mem = self.mem
        cutoff = iso(at - timedelta(days=7))
        f = 0.98 ** max(0.0, min(30.0, days_since or 1.0))
        with mem.lock:
            faded = mem.db.execute("UPDATE neuron_synapses SET w=w*? WHERE IFNULL(last_fired,'') < ?", (f, cutoff)).rowcount
            pruned = mem.db.execute("DELETE FROM neuron_synapses WHERE w < 0.05").rowcount
            mem.db.commit()
        merged = self.merge_duplicates(merge_kinds=merge_kinds, merge_sim=merge_sim, max_merges=max_merges, at=at)
        return {"synapses_faded": faded, "synapses_pruned": pruned, "merged": merged}

    def find_duplicates(self, merge_kinds=("research_fact",), merge_sim: float = 0.97, limit: int = 1000):
        mem = self.mem
        mem._load_cache()
        rows, mat = mem._rows, mem._mat
        idx = [i for i, r in enumerate(rows) if (r.get("kind") or "fact") in merge_kinds and not r.get("pinned")
               and (r.get("source") or "") not in ("taught", "seed", "assistant_note")]
        if len(idx) < 2:
            return []
        np = mem.np
        sub = mat[idx]
        S = sub @ sub.T
        np.fill_diagonal(S, 0)
        pairs, gone = [], set()
        a_s, b_s = np.where(np.triu(S) >= merge_sim)
        for a, b in sorted(zip(a_s.tolist(), b_s.tolist()), key=lambda p: -S[p[0], p[1]]):
            ra, rb = rows[idx[a]], rows[idx[b]]
            if int(ra.get("test") or 0) != int(rb.get("test") or 0) or ra["id"] in gone or rb["id"] in gone:
                continue
            keep, drop = (ra, rb) if (ra["created_at"], ra["id"]) <= (rb["created_at"], rb["id"]) else (rb, ra)
            pairs.append((int(keep["id"]), int(drop["id"]), float(S[a, b])))
            gone.add(drop["id"])
            if len(pairs) >= limit:
                break
        return pairs

    def merge_duplicates(self, *, merge_kinds=("research_fact",), merge_sim: float = 0.97, max_merges: int = 40,
                         at: datetime | None = None, dry: bool = False) -> int:
        from .memory import iso
        pairs = self.find_duplicates(merge_kinds, merge_sim, limit=max_merges)
        if dry:
            return len(pairs)
        mem = self.mem
        t = iso(at)
        with mem.lock:
            for keep, drop, sim in pairs:
                r = mem.db.execute("SELECT strength FROM memories WHERE id=?", (drop,)).fetchone()
                mem.db.execute("UPDATE memories SET strength=MIN(8.0, strength + ?*0.5), updated_at=? WHERE id=?",
                               (float(r["strength"] or 0) if r else 0.0, t, keep))
                mem.db.execute("UPDATE memories SET archived=1, updated_at=? WHERE id=?", (t, drop))
                # re-point the dropped neuron's links/synapses to the kept one (originals stay for history)
                mem.db.execute("INSERT OR IGNORE INTO links(from_id,to_id,type,weight,created_at,updated_at) "
                               "SELECT ?, to_id, type, weight, created_at, ? FROM links WHERE from_id=? AND to_id<>?",
                               (keep, t, drop, keep))
                mem.db.execute("INSERT OR IGNORE INTO links(from_id,to_id,type,weight,created_at,updated_at) "
                               "SELECT from_id, ?, type, weight, created_at, ? FROM links WHERE to_id=? AND from_id<>?",
                               (keep, t, drop, keep))
                mem.db.execute("INSERT OR IGNORE INTO links(from_id,to_id,type,weight,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                               (keep, drop, "merged_into", round(sim, 3), t, t))
            mem.db.commit()
            if pairs:
                mem._changed()
        if pairs:
            mem.log(f"sleep merged {len(pairs)} near-duplicate neurons: {[(k, d) for k, d, _ in pairs][:20]}")
        return len(pairs)
