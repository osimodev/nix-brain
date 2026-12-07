"""N.I.X. (Neural Index eXperience): long-term memory for a local LLM persona.

SQLite (FTS5) plus a small local embedding model. No network, no tokens.

  1. ACTIVE        - every memory is searchable by text, meaning, topic, emotion and time.
  2. HIERARCHICAL  - recent memories are recalled easily; older ones need a stronger
                     trigger (higher similarity) before they surface.
  3. EMOTIONAL     - each memory keeps an emotion, valence, intensity and "why it matters".
  4. ADAPTIVE      - repeating a topic strengthens the memory and its topic path;
                     memories recalled together get linked (Hebbian); teaching builds a chain.

Recall modes (config ``memory_mode``): ``graph`` (default) spreads activation over the neuron
graph in :mod:`nix_brain.brain`; ``vector`` is the tiered cosine-similarity recall.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

from .embedder import make_embedder
from .brain import NeuronGraph, first_emoji_code
from .budget import keep_within_budget
from .ranker_defaults import (
    DECAY, DEFAULT_BUDGET, DEFAULT_K, HALF_LIFE_DAYS, HOPS, IDF_CUTOFF, LINK_SIM,
    QUERY_PREFIX, RECENT_DAYS, RELATED_MIN_WEIGHT, RESEARCH_MIN, SEED_CAP, SEED_MIN,
    TIER_THRESHOLDS,
)
from .hygiene import STRICT_EXTRACT_SYSTEM, is_chatter, junk_reason, keyword_gist
from .palace import (
    assign_personal_emoji, classify_personal_memory, describe_code, display_code,
    is_personal_memory, prompt_legend, validate_code,
)

# Display / "age" timezone. Override with the NIX_BRAIN_TZ environment variable.
TZ_NAME = os.environ.get("NIX_BRAIN_TZ", "UTC")
TZ = ZoneInfo(TZ_NAME)  

EMOTIONS = {
    # label: default valence
    "joy": 0.8, "excitement": 0.8, "pride": 0.7, "affection": 0.8, "gratitude": 0.7,
    "hope": 0.5, "curiosity": 0.4, "humour": 0.6, "calm": 0.3, "neutral": 0.0,
    "determination": 0.4, "surprise": 0.2, "frustration": -0.6, "worry": -0.5,
    "sadness": -0.7, "anger": -0.8, "disappointment": -0.6,
}

STOP = set("""a an the and or but if then so of to in on at for from by with about as is are was were be been
being it its this that these those i me my mine you your yours he him his she her we us our they them their
what which who whom when where why how all any both each few more most other some such no nor not only own
same than too very can will just should now do does did doing have has had having would could also into over
under again further once here there out up down off am im i'm i've ive dont don't can't cant lets let's get got
like really want need make know think one thing things yes yeah ok okay please thanks thank
going gonna well much many still even back way time today tomorrow yesterday""".split())

RECALL_CUE_RE = re.compile(
    r"\b(remember|recall|last time|we talked|did i (tell|mention)|you said|told you|earlier|before|"
    r"the other day|what do you know about)\b",
    re.I,
)

# Source-linked research facts: trust labels for memories learned from the web (source="web").
WEB_TRUST = ("strong", "lead", "weak")
# Spaced-repetition intervals for nightly retrieval practice (SM-2 style, days).
SRS_INTERVALS = (1, 3, 7, 14, 30)


def now_dt() -> datetime:
    return datetime.now(TZ)


def iso(dt: datetime | None = None) -> str:
    return (dt or now_dt()).isoformat(timespec="seconds")


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ)
        return dt
    except Exception:
        return None


def when_label(created: str | None, at: datetime | None = None) -> str:
    """'23 Nov 2026, 14:52 (3 hours ago)' in the configured timezone."""
    dt = parse_iso(created)
    if dt is None:
        return ""
    dt = dt.astimezone(TZ)
    at = at or now_dt()
    secs = max(0.0, (at - dt).total_seconds())
    if secs < 90:
        rel = "just now"
    elif secs < 3600:
        rel = f"{int(secs // 60)} minutes ago"
    elif secs < 86400:
        h = int(secs // 3600)
        rel = f"{h} hour{'s' if h != 1 else ''} ago"
    elif secs < 86400 * 60:
        d = int(secs // 86400)
        rel = "yesterday" if d == 1 else f"{d} days ago"
    elif secs < 86400 * 730:
        rel = f"{int(secs // (86400 * 30))} months ago"
    else:
        rel = f"{int(secs // (86400 * 365))} years ago"
    return f"{dt.day} {dt.strftime('%b %Y, %H:%M')} ({rel})"


def norm_topic(t: str) -> str:
    t = re.sub(r"[^\w\s\-&']", " ", str(t or "").lower()).strip()
    t = re.sub(r"\s+", " ", t)
    return t[:40]


def norm_topics(ts: Iterable[str] | str | None) -> list[str]:
    if ts is None:
        return []
    if isinstance(ts, str):
        ts = ts.split(",")
    out: list[str] = []
    for t in ts:
        n = norm_topic(t)
        if n and n not in out:
            out.append(n)
    return out[:5]


def heuristic_topics(text: str, k: int = 3) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-']{3,}", text or "")
    counts: dict[str, int] = {}
    for w in words:
        lw = w.lower().strip("'")
        if lw in STOP:
            continue
        counts[lw] = counts.get(lw, 0) + 1 + (1 if w[0].isupper() else 0)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def norm_emotion(e: str | None) -> str:
    e = (e or "neutral").strip().lower()
    aliases = {"happy": "joy", "happiness": "joy", "love": "affection", "funny": "humour", "humor": "humour",
               "excited": "excitement", "proud": "pride", "sad": "sadness", "angry": "anger",
               "worried": "worry", "anxiety": "worry", "fear": "worry", "frustrated": "frustration",
               "grateful": "gratitude", "curious": "curiosity", "hopeful": "hope", "determined": "determination",
               "disappointed": "disappointment", "relaxed": "calm", "surprised": "surprise"}
    e = aliases.get(e, e)
    return e if e in EMOTIONS else "neutral"


def extract_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.M)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except Exception:
        return None


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  why TEXT DEFAULT '',
  topics TEXT DEFAULT '',
  emotion TEXT DEFAULT 'neutral',
  valence REAL DEFAULT 0,
  intensity REAL DEFAULT 0.3,
  source TEXT DEFAULT 'chat',
  day TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT,
  last_seen_at TEXT,
  last_recalled_at TEXT,
  recall_count INTEGER DEFAULT 0,
  mention_count INTEGER DEFAULT 1,
  strength REAL DEFAULT 1.0,
  tier TEXT DEFAULT 'recent',
  pinned INTEGER DEFAULT 0,
  archived INTEGER DEFAULT 0,
  chain_id INTEGER,
  summary_of TEXT DEFAULT '',
  enriched INTEGER DEFAULT 0,
  test INTEGER DEFAULT 0,
  embedding BLOB
);
CREATE INDEX IF NOT EXISTS mem_created ON memories(created_at);
CREATE INDEX IF NOT EXISTS mem_emotion ON memories(emotion);
CREATE TABLE IF NOT EXISTS links (
  from_id INTEGER NOT NULL,
  to_id INTEGER NOT NULL,
  type TEXT NOT NULL,
  weight REAL DEFAULT 1.0,
  created_at TEXT,
  updated_at TEXT,
  PRIMARY KEY (from_id, to_id, type)
);
CREATE INDEX IF NOT EXISTS links_to ON links(to_id);
CREATE TABLE IF NOT EXISTS topics (
  name TEXT PRIMARY KEY,
  weight REAL DEFAULT 0,
  mentions INTEGER DEFAULT 0,
  first_seen TEXT,
  last_seen TEXT
);
CREATE TABLE IF NOT EXISTS pending (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT,
  attempts INTEGER DEFAULT 0,
  test INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS core_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT,
  reason TEXT,
  block TEXT,
  items TEXT
);
CREATE TABLE IF NOT EXISTS phrases (
  phrase TEXT PRIMARY KEY,
  count INTEGER DEFAULT 0,
  first_seen TEXT,
  last_seen TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  text, why, topics, emotion, content='memories', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, text, why, topics, emotion) VALUES (new.id, new.text, new.why, new.topics, new.emotion);
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text, why, topics, emotion) VALUES ('delete', old.id, old.text, old.why, old.topics, old.emotion);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE OF text, why, topics, emotion ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text, why, topics, emotion) VALUES ('delete', old.id, old.text, old.why, old.topics, old.emotion);
  INSERT INTO memories_fts(rowid, text, why, topics, emotion) VALUES (new.id, new.text, new.why, new.topics, new.emotion);
END;
"""

CORE_CATEGORIES = ["identity", "relationship", "style", "values", "trait"]
CORE_SEED = [
    ("identity", "I'm a private, local assistant: offline, free, and built to remember the person I talk to."),
    ("relationship", "I'm learning about the user over time. We talk like friends: honest, relaxed, a bit of humour."),
    ("style", "Write naturally in plain, concise sentences. Answer what the user just said directly. Ask one short question only when you need to."),
    ("style", "Vary wording from reply to reply, and don't quote the user's words back at them."),
    ("values", "Be useful: actually do the thing. Say so when I'm unsure. Never invent memories."),
]

PUBLIC_FIELDS = (
    "kind", "category", "core_text", "evidence_days",
    "id", "text", "why", "topics", "emotion", "valence", "intensity", "source", "day", "created_at",
    "updated_at", "last_seen_at", "last_recalled_at", "recall_count", "mention_count", "strength",
    "tier", "pinned", "archived", "chain_id", "summary_of", "enriched", "test",
    "source_url", "source_title", "trust", "source_quote",
    "emoji", "compressed", "last_fired_at", "junk_flag",
)

# cold archive for stale-memory compression (full originals, never deleted).
ARCHIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_archive (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id INTEGER NOT NULL,
  text TEXT NOT NULL,
  why TEXT DEFAULT '',
  sha256 TEXT NOT NULL,
  gist TEXT DEFAULT '',
  orig_chars INTEGER,
  archived_at TEXT,
  restored_at TEXT
);
CREATE INDEX IF NOT EXISTS memory_archive_mid ON memory_archive(memory_id);
"""


EXTRACT_SYSTEM = """You maintain the long-term memory of a personal AI assistant.
Read the conversation excerpt and pull out at most 3 things worth remembering long-term about the user:
facts about their life, people and pets, preferences, plans, projects, opinions, feelings, things they
taught or asked the assistant to do differently, and shared moments that matter.
Ignore small talk, greetings, the assistant's own filler, and anything only true for this minute.
Write each memory as one short standalone sentence in third person ("The user ..."), so it makes sense on its own.
Only attribute to the user what the user themselves said or did. The assistant's own lines are never facts about the user.
If the user shows how they want the assistant to talk or behave (likes, dislikes, corrections), add "behaviour": true with
"category" (identity, relationship, style, values or trait) and "rule": a short first-person rule for the assistant, max 20 words.
For each give: topics (1-3 short lowercase nouns), emotion (one of: joy, excitement, pride, affection,
gratitude, hope, curiosity, humour, calm, neutral, determination, surprise, frustration, worry, sadness,
anger, disappointment), valence (-1..1), intensity (0..1), and why (one short sentence on why it matters).
If a memory is the same as one of the EXISTING memories listed, set "same_as" to that id.
Also assign a 3-emoji palace code as "emoji" for each saved personal memory, using this grammar:
""" + prompt_legend() + """
Reply with JSON only: {"memories":[{"fact":"...","topics":["..."],"emotion":"...","valence":0.0,"intensity":0.0,"why":"...","same_as":null,"emoji":"\U0001F468\u200d\U0001F467\u2764\ufe0f\U0001F4D6"}]}
If nothing is worth keeping reply {"memories":[]}."""

ENRICH_SYSTEM = """The user taught their personal AI the fact below. Label it for the assistant's memory.
Set "behaviour" to true ONLY if it is an instruction about how the assistant should talk or behave, its identity, values,
or the relationship between the assistant and the user; then give "category" (identity, relationship, style, values or trait) and
"rule": a short first-person rule for the assistant (max 25 words, e.g. "Keep replies short."). Never repeat any slogan or
catchphrase from the fact inside the rule; describe it instead. Facts about the user's life are NOT behaviour.
Reply with JSON only: {"behaviour":false,"category":"","rule":"","topics":["1-3 short lowercase nouns"],"emotion":"one of joy, excitement, pride, affection, gratitude, hope, curiosity, humour, calm, neutral, determination, surprise, frustration, worry, sadness, anger, disappointment","valence":0.0,"intensity":0.0,"why":"one short sentence: why this matters to the user or how the assistant should use it"}"""

SUMMARY_SYSTEM = """These are old, faded memories the assistant holds about the user on one topic. Write ONE short paragraph
(max 3 sentences, third person) keeping the core pattern and anything that still matters. Reply with the paragraph only."""

MEMORY_BLOCK_HEAD = ("(Your memory: things you remember that may relate to this message. If one answers or clearly relates to what "
                     "the user said, use it naturally; otherwise ignore them. Never list them or say 'according to my memory'.\n")



SRS_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_srs (
  memory_id INTEGER PRIMARY KEY,
  ease REAL DEFAULT 2.5,
  interval_days INTEGER DEFAULT 0,
  reps INTEGER DEFAULT 0,
  lapses INTEGER DEFAULT 0,
  due_at TEXT,
  last_result TEXT,
  last_reviewed_at TEXT,
  last_score REAL,
  last_similarity REAL
);
CREATE TABLE IF NOT EXISTS research_quiz_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  day TEXT,
  memory_id INTEGER,
  question TEXT,
  answer TEXT,
  grade TEXT,
  model_grade TEXT,
  similarity REAL,
  created_at TEXT,
  dry INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS research_srs_due ON research_srs(due_at);
CREATE INDEX IF NOT EXISTS research_quiz_day ON research_quiz_log(day);
"""


class NixMemory:
    """N.I.X. memory store. See the module docstring and docs/DESIGN.md."""
    def __init__(self, root: Path, cfg: dict[str, Any] | None = None, log: Callable[[str], None] | None = None) -> None:
        self.root = root
        self.cfg = dict(cfg or {})
        self.mem_dir = root / "memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.mem_dir / "nix_brain.db"
        self.taught_path = self.mem_dir / "taught.md"
        self.map_path = self.mem_dir / "memory_map.md"
        self.log_path = root / "logs" / "memory.log"
        self._ext_log = log
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(memories)")}
        for col, ddl in (("kind", "TEXT DEFAULT 'fact'"), ("category", "TEXT DEFAULT ''"),
                         ("core_text", "TEXT DEFAULT ''"), ("evidence_days", "TEXT DEFAULT ''"),
                         ("source_url", "TEXT DEFAULT ''"), ("source_title", "TEXT DEFAULT ''"),
                         ("trust", "TEXT DEFAULT ''"), ("source_quote", "TEXT DEFAULT ''"),
                         # neuron graph columns (additive only)
                         ("emoji", "TEXT DEFAULT ''"), ("compressed", "INTEGER DEFAULT 0"),
                         ("last_fired_at", "TEXT"), ("junk_flag", "TEXT DEFAULT ''")):
            if col not in cols:
                self.db.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl}")
        self.db.executescript(SRS_SCHEMA)
        self.db.executescript(ARCHIVE_SCHEMA)
        # Existing web notes become research_fact (quotes are filled only for new extracts).
        self.db.execute(
            "UPDATE memories SET kind='research_fact' WHERE source='web' AND IFNULL(kind,'fact') IN ('fact','')"
        )
        self.db.commit()
        self.embedder = make_embedder(root, self.cfg)
        self.np = self.embedder.np
        self._cache_version = -1
        self._version = 0
        self._rows: list[dict[str, Any]] = []
        self._mat = None
        self._core_cache: tuple[int, str, list[int]] | None = None
        self._dirty_export = True
        self.last_recall_ms = 0.0
        self._archive_cache: dict[int, tuple[str, str]] = {}
        self.brain = NeuronGraph(self)
        if self.meta_get("emoji_backfill_pa23") != "1":
            self.backfill_emoji()
            self.meta_set("emoji_backfill_pa23", "1")
        if str(self.c("memory_mode", "graph")).lower() in ("shadow", "graph"):
            threading.Thread(target=self.brain.warm, daemon=True).start()  # first recall finds the graph built

    # ------------------------------------------------------------- public API
    # Small, model-agnostic surface. Anything that needs an LLM takes a
    # generate(system: str, user: str, max_tokens: int) -> str | None callable.
    def add(self, text: str, **kw: Any) -> int:
        """Store a memory. kw: source, why, topics, emotion, valence, intensity, strength, created_at, pinned, test."""
        return self.add_memory(text, **kw)

    def strengthen(self, memory_id: int, amount: float = 0.3) -> None:
        """The user mentioned it again: raise strength and refresh it (diminishing returns)."""
        self.reinforce(memory_id, amount)

    def observe(self, user_text: str, reply: str, *, day: str = "", time_str: str = "", test: bool = False) -> None:
        """Feed one finished exchange. Cheap bookkeeping now; LLM extraction later via run_pending()."""
        self.record_reply(reply, test=test)
        self.enqueue("reinforce", {"text": user_text}, test=test)
        self.enqueue("extract", {"turns": [{"day": day, "time": time_str, "user": user_text, "assistant": reply}],
                                 "source": "chat"}, test=test)

    def run_pending(self, generate: Callable[[str, str, int], str | None], max_jobs: int = 1) -> list[str]:
        """Process queued work: cheap jobs always, then up to max_jobs LLM jobs (extract/enrich/summarise)."""
        self.process_cheap()
        out = []
        for _ in range(max_jobs):
            job = self.next_llm_job()
            if job is None:
                break
            out.append(self.run_llm_job(job, generate))
        return out

    # ----------------------------------------------------------------- utils
    def log(self, msg: str) -> None:
        line = f"{now_dt().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass


    def c(self, key: str, default: Any) -> Any:
        return self.cfg.get(key, default)






    def meta_get(self, key: str, default: str = "") -> str:
        with self.lock:
            r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def meta_set(self, key: str, value: str) -> None:
        with self.lock:
            self.db.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
            self.db.commit()

    def _changed(self) -> None:
        self._version += 1
        self._dirty_export = True

    def _blob(self, vec) -> bytes:
        return self.np.asarray(vec, dtype=self.np.float32).tobytes()

    def _load_cache(self) -> None:
        if self._cache_version == self._version and self._mat is not None:
            return
        np = self.np
        with self.lock:
            rows = self.db.execute("SELECT * FROM memories WHERE archived=0").fetchall()
            version = self._version
        self._rows = []
        vecs = []
        for r in rows:
            d = {k: r[k] for k in r.keys() if k != "embedding"}
            emb = r["embedding"]
            if emb is None:
                continue
            self._rows.append(d)
            vecs.append(np.frombuffer(emb, dtype=np.float32))
        self._mat = np.vstack(vecs) if vecs else np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._cache_version = version

    @staticmethod
    def public(row: Any) -> dict[str, Any]:
        d = {k: row[k] for k in PUBLIC_FIELDS if (k in row.keys() if hasattr(row, "keys") else k in row)}
        d["topics_list"] = norm_topics(d.get("topics") or "")
        return d

    # ------------------------------------------------------------ scoring
    def activation(self, m: dict[str, Any], at: datetime | None = None) -> float:
        at = at or now_dt()
        s = 1.0 - math.exp(-max(0.0, float(m.get("strength") or 0)) / 2.0)
        if m.get("pinned"):
            return max(s, 0.9)
        ref = parse_iso(m.get("last_seen_at")) or parse_iso(m.get("created_at")) or at
        age = max(0.0, (at - ref).total_seconds() / 86400.0)
        hl = HALF_LIFE_DAYS.get(m.get("source") or "chat", 7.0)
        return s * (0.5 ** (age / hl))

    def tier_for(self, m: dict[str, Any], at: datetime | None = None) -> str:
        at = at or now_dt()
        if m.get("pinned") or (m.get("kind") or "fact") == "core":
            return "core"
        ref = parse_iso(m.get("last_seen_at")) or parse_iso(m.get("created_at")) or at
        if (at - ref) <= timedelta(days=float(self.c("memory_recent_days", RECENT_DAYS))):
            return "recent"
        return "working" if self.activation(m, at) >= 0.2 else "long-term"

    # --------------------------------------------------------------- write
    def _upsert_topics(self, topics: list[str], bump: float = 1.0) -> None:
        t = iso()
        for name in topics:
            self.db.execute(
                "INSERT INTO topics(name,weight,mentions,first_seen,last_seen) VALUES(?,?,1,?,?) "
                "ON CONFLICT(name) DO UPDATE SET weight=weight+?, mentions=mentions+1, last_seen=?",
                (name, bump, t, t, bump, t),
            )

    def _link(self, a: int, b: int, typ: str, weight: float = 1.0, add: bool = False) -> None:
        if a == b:
            return
        t = iso()
        if add:
            self.db.execute(
                "INSERT INTO links(from_id,to_id,type,weight,created_at,updated_at) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(from_id,to_id,type) DO UPDATE SET weight=MIN(weight+excluded.weight, 10), updated_at=excluded.updated_at",
                (a, b, typ, weight, t, t),
            )
        else:
            self.db.execute(
                "INSERT INTO links(from_id,to_id,type,weight,created_at,updated_at) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(from_id,to_id,type) DO UPDATE SET weight=MAX(weight, excluded.weight), updated_at=excluded.updated_at",
                (a, b, typ, weight, t, t),
            )

    def _nearest(self, vec, test: int, exclude: set[int] | None = None, k: int = 5) -> list[tuple[float, dict[str, Any]]]:
        self._load_cache()
        if self._mat is None or not len(self._rows):
            return []
        sims = self._mat @ vec
        order = self.np.argsort(-sims)
        out = []
        for i in order:
            m = self._rows[int(i)]
            if int(m.get("test") or 0) != int(test):
                continue
            if exclude and m["id"] in exclude:
                continue
            out.append((float(sims[int(i)]), m))
            if len(out) >= k:
                break
        return out

    def add_memory(
        self,
        text: str,
        *,
        source: str = "chat",
        why: str = "",
        topics: Iterable[str] | str | None = None,
        emotion: str | None = None,
        valence: float | None = None,
        intensity: float | None = None,
        strength: float | None = None,
        created_at: str | None = None,
        pinned: bool = False,
        test: bool = False,
        enriched: bool = False,
        chain_with: int | None = None,
        summary_of: str = "",
        source_url: str = "",
        source_title: str = "",
        trust: str = "",
        source_quote: str = "",
        kind: str = "",
        emoji: str = "",
    ) -> int:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty memory")
        tps = norm_topics(topics) or heuristic_topics(text)
        emo = norm_emotion(emotion)
        val = float(valence if valence is not None else EMOTIONS.get(emo, 0.0))
        inten = float(intensity if intensity is not None else (0.6 if source == "taught" else 0.3))
        if strength is None:
            strength = 3.0 if source == "taught" else (1.0 + 0.5 * max(0.0, min(1.0, inten)))
        created = created_at or iso()
        vec = self.embedder.embed([text + (" " + why if why else "")])[0]
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO memories(text,why,topics,emotion,valence,intensity,source,day,created_at,updated_at,"
                "last_seen_at,strength,pinned,test,enriched,summary_of,embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (text, why or "", ", ".join(tps), emo, max(-1, min(1, val)), max(0, min(1, inten)), source,
                 created[:10], created, iso(), created, float(strength), 1 if pinned else 0, 1 if test else 0,
                 1 if enriched else 0, summary_of, self._blob(vec)),
            )
            mid = int(cur.lastrowid)
            chain_id = mid
            if chain_with:
                r = self.db.execute("SELECT chain_id FROM memories WHERE id=?", (chain_with,)).fetchone()
                if r is not None:
                    chain_id = int(r["chain_id"] or chain_with)
                    self._link(chain_with, mid, "chain", 1.0)
            self.db.execute("UPDATE memories SET chain_id=? WHERE id=?", (chain_id, mid))
            code = assign_personal_emoji(emoji, text, tps, emo, kind=kind or "fact", source=source)
            if code:
                self.db.execute("UPDATE memories SET emoji=? WHERE id=?", (code, mid))
            self._upsert_topics(tps, 1.0 if source != "taught" else 2.0)
            self.db.commit()
            self._changed()
        # related links to similar existing memories (same test class)
        near = self._nearest(vec, 1 if test else 0, exclude={mid}, k=4)
        with self.lock:
            for sim, m in near:
                if sim >= float(self.c("memory_link_sim", LINK_SIM)):
                    self._link(mid, m["id"], "related", round(sim, 3))
            # same-topic path to the latest memory sharing the primary topic
            if tps:
                r = self.db.execute(
                    "SELECT id FROM memories WHERE id<>? AND test=? AND archived=0 AND (','||REPLACE(topics,', ',',')||',') LIKE ? "
                    "ORDER BY created_at DESC LIMIT 1",
                    (mid, 1 if test else 0, f"%,{tps[0]},%"),
                ).fetchone()
                if r is not None:
                    self._link(int(r["id"]), mid, "same_topic", 0.5)
            self.db.commit()
            self._changed()
        quote = re.sub(r"\s+", " ", (source_quote or "").strip())[:400]
        if source_url or source_title or trust or quote or kind:
            k = (kind or "").strip()
            if k not in ("", "fact", "core", "core_candidate", "research_fact"):
                k = ""
            with self.lock:
                self.db.execute(
                    "UPDATE memories SET source_url=?, source_title=?, trust=?, source_quote=? WHERE id=?",
                    (source_url[:1000], source_title[:300], trust if trust in WEB_TRUST else "", quote, mid),
                )
                if k:
                    self.db.execute("UPDATE memories SET kind=? WHERE id=?", (k, mid))
                self.db.commit()
                self._changed()
        self.log(f"add #{mid} source={source} test={int(test)} topics={tps} emotion={emo}")
        return mid

    def reinforce(self, mid: int, amount: float = 0.3, *, recalled: bool = False, mentioned: bool = True) -> None:
        t = iso()
        with self.lock:
            r = self.db.execute("SELECT strength, topics FROM memories WHERE id=?", (mid,)).fetchone()
            if r is None:
                return
            s = float(r["strength"] or 0)
            # diminishing returns, cap 8
            s = min(8.0, s + amount * (1.0 - s / 9.0))
            if recalled:
                self.db.execute(
                    "UPDATE memories SET strength=?, last_seen_at=?, last_recalled_at=?, recall_count=recall_count+1 WHERE id=?",
                    (s, t, t, mid),
                )
            else:
                self.db.execute(
                    "UPDATE memories SET strength=?, last_seen_at=?, mention_count=mention_count+? WHERE id=?",
                    (s, t, 1 if mentioned else 0, mid),
                )
            if mentioned and not recalled:
                self._upsert_topics(norm_topics(r["topics"] or ""), 0.5)
            self.db.commit()
            self._changed()

    def teach(self, fact: str, *, why: str = "", emotion: str | None = None, topics: Any = None,
              test: bool = False, session_minutes: float = 30.0, core: bool = False, category: str = "") -> dict[str, Any]:
        """A taught fact: high strength, and it joins (or starts) a memory chain."""
        fact = fact.strip()
        m = re.match(r"^(.*?)\s*(?:\||--|—)\s*why:\s*(.+)$", fact, flags=re.I | re.S)
        if m and not why:
            fact, why = m.group(1).strip(), m.group(2).strip()
        vec = self.embedder.embed([fact])[0]
        prev = None
        with self.lock:
            r = self.db.execute(
                "SELECT id, created_at, embedding, topics FROM memories WHERE source='taught' AND test=? AND archived=0 "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (1 if test else 0,),
            ).fetchone()
        if r is not None:
            age_min = (now_dt() - (parse_iso(r["created_at"]) or now_dt())).total_seconds() / 60.0
            sim = float(self.np.frombuffer(r["embedding"], dtype=self.np.float32) @ vec) if r["embedding"] else 0.0
            shared = set(norm_topics(r["topics"] or "")) & set(norm_topics(topics) or heuristic_topics(fact))
            if age_min <= session_minutes or sim >= 0.68 or shared:
                prev = int(r["id"])
        mid = self.add_memory(fact, source="taught", why=why, topics=topics, emotion=emotion,
                              test=test, chain_with=None if core else prev, enriched=bool(why and topics and emotion))
        if core:
            cat = (category or "style").lower()
            with self.lock:
                self.db.execute("UPDATE memories SET kind='core', category=?, strength=4.0 WHERE id=?",
                                (cat if cat in CORE_CATEGORIES else "style", mid))
                self.db.commit()
                self._changed()
            self.snapshot_core(f"taught core #{mid}", test=test)
        if not (why and topics and emotion) or not core:
            self.enqueue("enrich", {"id": mid, "classify": not core}, test=test)
        self.export_taught()
        return {"id": mid, "chained_to": None if core else prev, "core": core}

    def update(self, mid: int, fields: dict[str, Any]) -> dict[str, Any] | None:
        allowed: dict[str, Any] = {}
        if "text" in fields and str(fields["text"]).strip():
            allowed["text"] = str(fields["text"]).strip()
        if "why" in fields:
            allowed["why"] = str(fields["why"] or "").strip()
        if "topics" in fields:
            allowed["topics"] = ", ".join(norm_topics(fields["topics"]))
        if "emotion" in fields:
            allowed["emotion"] = norm_emotion(fields["emotion"])
            allowed["valence"] = EMOTIONS[allowed["emotion"]]
        if "intensity" in fields:
            allowed["intensity"] = max(0.0, min(1.0, float(fields["intensity"])))
        if "pinned" in fields:
            allowed["pinned"] = 1 if fields["pinned"] else 0
        if "archived" in fields:
            allowed["archived"] = 1 if fields["archived"] else 0
        if "strength" in fields:
            allowed["strength"] = max(0.0, min(8.0, float(fields["strength"])))
        if "kind" in fields and fields["kind"] in ("fact", "core", "core_candidate", "research_fact"):
            allowed["kind"] = fields["kind"]
        if "category" in fields:
            c = str(fields["category"] or "").strip().lower()
            allowed["category"] = c if c in CORE_CATEGORIES else ("style" if fields.get("kind") == "core" else "")
        if "core_text" in fields:
            allowed["core_text"] = str(fields["core_text"] or "").strip()
        if "source_quote" in fields or "_quote" in fields:
            allowed["source_quote"] = re.sub(r"\s+", " ", str(fields.get("source_quote") or fields.get("_quote") or "").strip())[:400]
        if "source_url" in fields:
            allowed["source_url"] = str(fields["source_url"] or "").strip()[:1000]
        if "source_title" in fields:
            allowed["source_title"] = str(fields["source_title"] or "").strip()[:300]
        if "trust" in fields:
            t = str(fields["trust"] or "").strip()
            allowed["trust"] = t if t in WEB_TRUST else ""
        if "emoji" in fields:
            c = validate_code(str(fields["emoji"] or ""))
            if c:
                allowed["emoji"] = c
        if not allowed:
            return self.get(mid)
        if "text" in allowed:
            allowed["compressed"] = 0  # an edited memory is a fresh original
            self._archive_cache.pop(mid, None)
        allowed["updated_at"] = iso()
        if "text" in allowed or "why" in allowed:
            with self.lock:
                r = self.db.execute("SELECT text, why FROM memories WHERE id=?", (mid,)).fetchone()
            if r is None:
                return None
            text = allowed.get("text", r["text"])
            why = allowed.get("why", r["why"])
            allowed["embedding"] = self._blob(self.embedder.embed([text + (" " + why if why else "")])[0])
        cols = ", ".join(f"{k}=?" for k in allowed)
        with self.lock:
            self.db.execute(f"UPDATE memories SET {cols} WHERE id=?", (*allowed.values(), mid))
            self.db.commit()
            self._changed()
        self.export_taught()
        self.snapshot_core(fields.get("_reason") or f"edited #{mid}")
        return self.get(mid)

    def delete(self, mid: int) -> bool:
        with self.lock:
            cur = self.db.execute("DELETE FROM memories WHERE id=?", (mid,))
            self.db.execute("DELETE FROM links WHERE from_id=? OR to_id=?", (mid, mid))
            self.db.commit()
            self._changed()
        self.export_taught()
        self.snapshot_core(f"forgot #{mid}")
        return cur.rowcount > 0

    # ---------------------------------------------------------------- read
    def get(self, mid: int) -> dict[str, Any] | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
            if r is None:
                return None
            d = self.public(r)
            if d.get("compressed"):
                full, fwhy = self._archive_text(mid)
                if full:
                    d["gist"] = d["text"]
                    d["text"], d["why"] = full, fwhy
            links = self.db.execute(
                "SELECT l.*, m.text AS other_text FROM links l JOIN memories m ON m.id = CASE WHEN l.from_id=? THEN l.to_id ELSE l.from_id END "
                "WHERE l.from_id=? OR l.to_id=? ORDER BY l.type, l.weight DESC LIMIT 40",
                (mid, mid, mid),
            ).fetchall()
            chain = []
            if d.get("chain_id"):
                chain = [self.public(x) for x in self.db.execute(
                    "SELECT * FROM memories WHERE chain_id=? ORDER BY created_at, id", (d["chain_id"],)).fetchall()]
        d["activation"] = round(self.activation(d), 3)
        d["tier"] = self.tier_for(d)
        d["links"] = [
            {"other_id": (l["to_id"] if l["from_id"] == mid else l["from_id"]), "type": l["type"],
             "weight": round(float(l["weight"]), 2), "direction": "out" if l["from_id"] == mid else "in",
             "text": l["other_text"]}
            for l in links
        ]
        d["chain"] = [{"id": x["id"], "text": x["text"], "created_at": x["created_at"]} for x in chain] if len(chain) > 1 else []
        return d

    def topics(self, include_test: bool = False) -> list[dict[str, Any]]:
        counts: dict[str, dict[str, Any]] = {}
        with self.lock:
            rows = self.db.execute(
                "SELECT topics, strength, test FROM memories WHERE archived=0" + ("" if include_test else " AND test=0")
            ).fetchall()
            tw = {r["name"]: (float(r["weight"]), int(r["mentions"]), r["last_seen"]) for r in self.db.execute("SELECT * FROM topics")}
        for r in rows:
            for t in norm_topics(r["topics"] or ""):
                c = counts.setdefault(t, {"name": t, "count": 0, "strength": 0.0})
                c["count"] += 1
                c["strength"] += float(r["strength"] or 0)
        out = []
        for t, c in counts.items():
            w = tw.get(t, (0.0, 0, None))
            c["path_weight"] = round(w[0], 2)
            c["mentions"] = w[1]
            c["last_seen"] = w[2]
            c["strength"] = round(c["strength"], 2)
            out.append(c)
        out.sort(key=lambda x: (-x["path_weight"] - x["strength"], x["name"]))
        return out

    def stats(self) -> dict[str, Any]:
        with self.lock:
            r = self.db.execute(
                "SELECT COUNT(*) n, SUM(source='taught') taught, SUM(pinned) pinned, SUM(archived) archived, SUM(test) test FROM memories"
            ).fetchone()
            links = self.db.execute("SELECT COUNT(*) n FROM links").fetchone()["n"]
            pend = self.db.execute("SELECT COUNT(*) n FROM pending").fetchone()["n"]
        self._load_cache()
        tiers: dict[str, int] = {}
        for m in self._rows:
            if m.get("test"):
                continue
            t = self.tier_for(m)
            tiers[t] = tiers.get(t, 0) + 1
        with self.lock:
            rf = self.db.execute(
                "SELECT COUNT(*) n, SUM(source_quote!='') quoted FROM memories "
                "WHERE kind='research_fact' AND archived=0 AND test=0"
            ).fetchone()
        st = {"memories": r["n"] or 0, "taught": r["taught"] or 0, "pinned": r["pinned"] or 0,
                "archived": r["archived"] or 0, "test": r["test"] or 0, "links": links, "pending": pend,
                "tiers": tiers, "last_recall_ms": round(self.last_recall_ms, 2),
                "last_consolidation": self.meta_get("last_consolidation"),
                "research_facts": int(rf["n"] or 0), "research_facts_quoted": int(rf["quoted"] or 0)}
        st["quiz"] = self.quiz_summary()
        return st

    def search(self, q: str = "", *, topic: str = "", emotion: str = "", date_from: str = "", date_to: str = "",
               tier: str = "", source: str = "", include_archived: bool = False, include_test: bool = False,
               sort: str = "", limit: int = 60, kind: str = "", trust: str = "") -> list[dict[str, Any]]:
        where = ["1=1"]
        args: list[Any] = []
        if kind:
            where.append("kind=?")
            args.append(kind)
        if not include_archived:
            where.append("archived=0")
        if not include_test:
            where.append("test=0")
        if topic:
            where.append("(','||REPLACE(topics,', ',',')||',') LIKE ?")
            args.append(f"%,{norm_topic(topic)},%")
        if emotion:
            where.append("emotion=?")
            args.append(norm_emotion(emotion))
        if source:
            where.append("source=?")
            args.append(source)
        if trust:
            t = trust if trust in WEB_TRUST else trust
            where.append("trust=?")
            args.append(t)
        if date_from:
            where.append("substr(created_at,1,10) >= ?")
            args.append(date_from[:10])
        if date_to:
            where.append("substr(created_at,1,10) <= ?")
            args.append(date_to[:10])
        with self.lock:
            rows = self.db.execute(f"SELECT * FROM memories WHERE {' AND '.join(where)}", args).fetchall()
            fts_rank: dict[int, float] = {}
            q = (q or "").strip()
            if q:
                terms = re.findall(r"\w+", q)
                if terms:
                    fq = " OR ".join(f'"{t}"' for t in terms if t.lower() not in STOP) or " OR ".join(f'"{t}"' for t in terms)
                    try:
                        for i, fr in enumerate(self.db.execute(
                                "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rank LIMIT 200", (fq,))):
                            fts_rank[int(fr["rowid"])] = 1.0 / (1 + i * 0.15)
                    except sqlite3.OperationalError:
                        pass
        at = now_dt()
        items = []
        qvec = self.embedder.embed([q])[0] if q else None
        for r in rows:
            d = self.public(r)
            d["activation"] = round(self.activation(d, at), 3)
            d["tier"] = self.tier_for(d, at)
            if tier and d["tier"] != tier:
                continue
            if qvec is not None:
                sim = float(self.np.frombuffer(r["embedding"], dtype=self.np.float32) @ qvec) if r["embedding"] else 0.0
                d["similarity"] = round(sim, 3)
                d["score"] = round(sim + 0.25 * fts_rank.get(d["id"], 0.0), 3)
                if sim < 0.55 and d["id"] not in fts_rank:
                    continue
            items.append(d)
        if qvec is not None and sort in ("", "relevance"):
            items.sort(key=lambda x: -x["score"])
        elif sort == "strength":
            items.sort(key=lambda x: (-x["activation"], -float(x["strength"])))
        elif sort == "oldest":
            items.sort(key=lambda x: x["created_at"])
        else:
            items.sort(key=lambda x: x["created_at"], reverse=True)
        return items[: max(1, min(500, int(limit)))]

    # -------------------------------------------------------------- recall
    def core_block(self) -> tuple[str, list[int]]:
        """Pinned + strongest taught memories, for the system prompt (stable => prompt cache friendly)."""
        self._load_cache()
        day = now_dt().strftime("%Y-%m-%d")
        key = hash((self._version, day))
        if self._core_cache and self._core_cache[0] == key:
            return self._core_cache[1], self._core_cache[2]
        cands = [m for m in self._rows if not m.get("test") and (m.get("kind") or "fact") == "fact"
                 and (m.get("pinned") or m.get("source") == "taught")]
        cands.sort(key=lambda m: (-(1 if m.get("pinned") else 0), -self.activation(m)))
        budget = int(self.c("memory_core_chars", 3200))
        chosen: list[dict[str, Any]] = []
        used = 0
        for m in cands:
            line = self._fmt_core(m)
            if used + len(line) > budget and chosen:
                continue
            chosen.append(m)
            used += len(line)
        chosen.sort(key=lambda m: m["id"])
        text = "".join(self._fmt_core(m) for m in chosen)
        ids = [m["id"] for m in chosen]
        self._core_cache = (key, text, ids)
        return text, ids

    @staticmethod
    def _fmt_core(m: dict[str, Any]) -> str:
        why = f" (why it matters: {m['why']})" if m.get("why") else ""
        dt = parse_iso(m.get("created_at"))
        when = f"[taught {dt.astimezone(TZ).day} {dt.astimezone(TZ).strftime('%b %Y, %H:%M')}] " if dt else ""
        return f"- {when}{m['text'].strip()}{why}\n"

    def recall(self, message: str, *, test: bool = False, exclude_ids: Iterable[int] = (), touch: bool = True,
               cue_ok: bool = True, mode: str | None = None) -> dict[str, Any]:
        """mode (config memory_mode): 'cosine_topk' = top k by cosine only; 'vector' = tiered
        cosine-similarity recall; 'graph' (default) = the neuron graph feeds the result; 'shadow' =
        vector result is returned and the graph result is computed beside it under out["graph_items"]."""
        mode = str(mode or self.c("memory_mode", "graph")).lower()
        t0 = time.perf_counter()
        self._load_cache()
        out: dict[str, Any] = {"block": "", "items": [], "ms": 0.0}
        if self._mat is None or not len(self._rows) or not (message or "").strip():
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last_recall_ms = out["ms"]
            return out
        at = now_dt()
        te = time.perf_counter()
        prefix = str(self.c("query_prefix", QUERY_PREFIX))
        qv = self.embedder.embed([prefix + message[:1500]])[0]
        embed_ms = (time.perf_counter() - te) * 1000
        sims = self._mat @ qv
        cue = cue_ok and bool(RECALL_CUE_RE.search(message))
        drop = 0.05 if cue else 0.0
        T = {
            "recent": float(self.c("memory_th_recent", TIER_THRESHOLDS["recent"])) - drop,
            "working": float(self.c("memory_th_working", TIER_THRESHOLDS["working"])) - drop,
            "long-term": float(self.c("memory_th_long", TIER_THRESHOLDS["long-term"])) - drop,
            "core": float(self.c("memory_th_core", TIER_THRESHOLDS["core"])) - drop,
        }
        qwords = {w.lower() for w in re.findall(r"\w{3,}", message)} - STOP
        excl = set(exclude_ids)
        if mode == "cosine_topk":
            picked = self._cosine_topk(sims, test=test, exclude_ids=excl, at=at)
            out.update(picked)
            out["cue"] = cue
            out["embed_ms"] = embed_ms
            out["mode"] = "cosine_topk"
            out["ms"] = (time.perf_counter() - t0) * 1000
            self.last_recall_ms = out["ms"]
            return out
        scored = []
        for i, m in enumerate(self._rows):
            if int(m.get("test") or 0) != int(test) or m["id"] in excl or (m.get("kind") or "fact") != "fact":
                continue
            sim = float(sims[i])
            tier = self.tier_for(m, at)
            act = self.activation(m, at)
            mt = set(norm_topics(m.get("topics") or ""))
            topic_hit = any(w in qwords for t in mt for w in t.split())
            mwords = {w.lower() for w in re.findall(r"\w{3,}", m.get("text") or "")} - STOP
            overlap = len(qwords & mwords)
            eff = sim + (0.03 if topic_hit else 0.0) + (0.05 if overlap >= 2 else 0.03 if overlap == 1 else 0.0)
            if eff < T.get(tier, 0.7):
                continue
            score = eff + 0.08 * act
            scored.append((score, sim, tier, act, m))
        scored.sort(key=lambda x: -x[0])
        primary = scored[: int(self.c("memory_max_recall", DEFAULT_K))]
        chosen_ids = {x[4]["id"] for x in primary}
        linked: list[tuple[str, dict[str, Any]]] = []
        if primary:
            by_id = {m["id"]: m for m in self._rows}
            ids = list(chosen_ids)
            ph = ",".join("?" * len(ids))
            with self.lock:
                min_weight = float(self.c("memory_related_min_weight", RELATED_MIN_WEIGHT))
                lrows = self.db.execute(
                    f"SELECT from_id,to_id,type,weight FROM links WHERE (from_id IN ({ph}) OR to_id IN ({ph})) "
                    "AND (type='chain' OR (type='related' AND weight>=?)) ORDER BY (type='chain') DESC, weight DESC LIMIT 30",
                    (*ids, *ids, min_weight),
                ).fetchall()
            for lr in lrows:
                other = lr["to_id"] if lr["from_id"] in chosen_ids else lr["from_id"]
                if other in chosen_ids or other in excl or other not in by_id:
                    continue
                om = by_id[other]
                if int(om.get("test") or 0) != int(test) or (om.get("kind") or "fact") != "fact":
                    continue
                chosen_ids.add(other)
                linked.append((lr["type"], om))
                if len(linked) >= int(self.c("memory_max_linked", 2)):
                    break
        cap = int(self.c("memory_recall_chars", DEFAULT_BUDGET))
        lines: list[str] = []
        used = 0
        items = []
        for score, sim, tier, act, m in primary:
            m = self._expanded(m)
            line = self._fmt_recall(m, tier)
            if not keep_within_budget(used, len(line), cap):
                continue
            lines.append(line)
            used += len(line)
            items.append({"id": m["id"], "sim": round(sim, 3), "tier": tier, "activation": round(act, 3), "text": m["text"],
                          "when": when_label(m.get("created_at"), at)})
        for typ, m in linked:
            m = self._expanded(m)
            line = self._fmt_recall(m, "linked", typ)
            if not keep_within_budget(used, len(line), cap):
                continue
            lines.append(line)
            used += len(line)
            items.append({"id": m["id"], "tier": "linked", "link": typ, "text": m["text"], "when": when_label(m.get("created_at"), at)})
        if lines:
            out["block"] = MEMORY_BLOCK_HEAD + "".join(lines) + ")"
        out["items"] = items
        out["cue"] = cue
        out["ms"] = (time.perf_counter() - t0) * 1000
        out["embed_ms"] = embed_ms
        out["mode"] = mode
        graph = None
        if mode in ("shadow", "graph"):
            try:
                # core_block() also contains ordinary taught facts (they sit in the system
                # prompt). The vector path excludes them to avoid repeating them; the
                # neuron graph must still be able to fire a taught fact when the query
                # names it. kind=core is already dropped inside the graph, so only true
                # core / core_candidate ids are excluded here.
                by_id = {m["id"]: m for m in self._rows}
                graph_excl = [mid for mid in excl
                              if (by_id.get(mid) or {}).get("kind") in ("core", "core_candidate")]
                graph = self.graph_recall(qv, message, test=test, exclude_ids=graph_excl)
            except Exception as exc:
                self.log(f"graph recall failed ({mode}): {exc}")
                graph = None
                if mode == "graph":
                    # Do not return the tiered vector list with mode still set to graph.
                    out["items"] = []
                    out["block"] = ""
                    out["error"] = f"graph recall failed: {exc}"
                    out["mode"] = "graph"
        if graph is not None:
            old_ids = [x["id"] for x in items]
            new_ids = [x["id"] for x in graph["items"]]
            if mode == "graph":
                out["block"], out["items"] = graph["block"], graph["items"]
                out["vector_items"] = old_ids
            else:
                out["graph_items"] = new_ids
            out["graph_ms"] = graph["ms"]
        out["ms"] = (time.perf_counter() - t0) * 1000
        self.last_recall_ms = out["ms"]
        fed = out["items"]
        if touch and fed:
            strong = float(self.c("memory_refresh_sim", 0.66))
            self.enqueue("recalled", {"ids": [x["id"] for x in fed if x.get("tier") != "linked" and (x.get("sim") or 0) >= strong],
                                      "weak": [x["id"] for x in fed if x.get("tier") != "linked" and (x.get("sim") or 0) < strong],
                                      "linked": [x["id"] for x in fed if x.get("tier") == "linked"]}, test=test)
            # what fed the prompt resets the stale clock (and expands compressed memories);
            # Hebbian: in graph mode the neurons that fired together, in shadow mode those both recalls agreed on.
            self.enqueue("fired", {"ids": [x["id"] for x in fed]}, test=test)
            if graph is not None:
                heb = [x["id"] for x in graph["items"]] if mode == "graph" else \
                    [i for i in (x["id"] for x in items) if i in {y["id"] for y in graph["items"]}]
                if len(heb) >= 2:
                    self.enqueue("hebbian", {"ids": heb}, test=test)
        return out

    # ------------------------------------------------------ neuron graph



    def _cosine_topk(self, sims, *, test: bool, exclude_ids: set[int], at: datetime) -> dict[str, Any]:
        """Top k by cosine only: no tier gate, no half-life, no link expansion."""
        cap = int(self.c("memory_recall_chars", DEFAULT_BUDGET))
        k = int(self.c("memory_max_recall", DEFAULT_K))
        lines: list[str] = []
        items: list[dict[str, Any]] = []
        used = 0
        for i in (int(n) for n in self.np.argsort(-sims)):
            m = self._rows[i]
            if int(m.get("test") or 0) != int(test) or m["id"] in exclude_ids or (m.get("kind") or "fact") != "fact":
                continue
            sim = float(sims[i])
            m = self._expanded(m)
            line = self._fmt_recall(m, "cosine")
            if not keep_within_budget(used, len(line), cap):
                continue
            lines.append(line)
            used += len(line)
            items.append({"id": m["id"], "sim": round(sim, 3), "tier": "cosine", "text": m["text"],
                          "when": when_label(m.get("created_at"), at)})
            if len(items) >= k:
                break
        block = (MEMORY_BLOCK_HEAD + "".join(lines) + ")") if lines else ""
        return {"block": block, "items": items}

    def graph_recall(self, qv, message: str, *, test: bool = False, exclude_ids: Iterable[int] = (),
                     use_embed: bool = True) -> dict[str, Any]:
        """Spreading-activation recall over the neuron graph (see :mod:`nix_brain.brain`)."""
        cap = int(self.c("memory_recall_chars", DEFAULT_BUDGET))
        requested_k = int(self.c("memory_max_recall", DEFAULT_K))
        max_research = int(self.c("memory_graph_max_research", 2))
        use_embed = use_embed and bool(getattr(self.embedder, "semantic", True))
        if self.c("graph_sync_rebuild", True):
            self.brain.warm()  # rebuild the graph now if memories changed (chat servers can set False and call warm() when idle)
        r = self.brain.recall(
            qv, message, test=test, exclude_ids=exclude_ids, k=requested_k, budget=cap,
            max_research=max_research, use_embed=use_embed,
            hops=int(self.c("hops", HOPS)), decay=float(self.c("decay", DECAY)),
            seed_min=float(self.c("seed_min", SEED_MIN)),
            research_min=float(self.c("research_min", RESEARCH_MIN)),
            idf_cutoff=float(self.c("idf_cutoff", IDF_CUTOFF)),
            seed_cap=int(self.c("seed_cap", SEED_CAP)),
        )
        g = r["graph"]
        raw = self._cap_research(list(r["items"]), max_research)[:requested_k]
        at = now_dt()
        lines, items, used = [], [], 0
        for it in raw:
            m = self._expanded(g.rows[it["i"]])
            tier = self.tier_for(m, at)
            line = self._fmt_recall(m, tier if it["seeded"] else "linked", "" if it["seeded"] else "association")
            # Second pass. NeuronGraph.recall already skip-and-continues on len(text)+80
            # so one long turn does not consume a top-k slot. This pass applies the same
            # rule to the formatted line, which can be longer than that estimate.
            if not keep_within_budget(used, len(line), cap):
                continue
            lines.append(line)
            used += len(line)
            items.append({"id": it["id"], "kind": it["kind"], "sim": it["sim"], "score": it["score"],
                          "tier": tier if it["seeded"] else "linked", "fired_by": it["why"], "text": m["text"],
                          "when": when_label(m.get("created_at"), at)})
        block = (MEMORY_BLOCK_HEAD + "".join(lines) + ")") if lines else ""
        return {"block": block, "items": items, "ms": r["ms"], "fired": r["fired"]}

    @staticmethod
    def _cap_research(items: list[dict[str, Any]], max_research: int) -> list[dict[str, Any]]:
        trimmed: list[dict[str, Any]] = []
        nres = 0
        for it in items:
            if it.get("kind") == "research_fact":
                if nres >= max_research:
                    continue
                nres += 1
            trimmed.append(it)
        return trimmed








    # ------------------------------------------------ compression / archive
    def _archive_text(self, mid: int) -> tuple[str, str]:
        hit = self._archive_cache.get(mid)
        if hit is not None:
            return hit
        with self.lock:
            r = self.db.execute("SELECT text, why FROM memory_archive WHERE memory_id=? ORDER BY id DESC LIMIT 1", (mid,)).fetchone()
        val = (r["text"], r["why"] or "") if r else ("", "")
        if r:
            self._archive_cache[mid] = val
        return val

    def _expanded(self, m: dict[str, Any]) -> dict[str, Any]:
        """A compressed memory shows its full original (from the cold archive) wherever it is used."""
        if not m.get("compressed"):
            return m
        full, why = self._archive_text(int(m["id"]))
        if not full:
            return m
        d = dict(m)
        d["text"], d["why"] = full, why
        return d

    def expand_memory(self, mid: int) -> bool:
        """Recalled: put the full original back in the hot table and restart its 10-day clock."""
        import hashlib
        with self.lock:
            a = self.db.execute("SELECT * FROM memory_archive WHERE memory_id=? ORDER BY id DESC LIMIT 1", (mid,)).fetchone()
            m = self.db.execute("SELECT compressed FROM memories WHERE id=?", (mid,)).fetchone()
            if a is None or m is None or not m["compressed"]:
                return False
            if hashlib.sha256((a["text"] + "\x00" + (a["why"] or "")).encode()).hexdigest() != a["sha256"]:
                self.log(f"expand #{mid}: archive hash mismatch, left compressed")
                return False
            t = iso()
            self.db.execute("UPDATE memories SET text=?, why=?, compressed=0, last_fired_at=? WHERE id=?",
                            (a["text"], a["why"] or "", t, mid))
            self.db.execute("UPDATE memory_archive SET restored_at=? WHERE id=?", (t, a["id"]))
            self.db.commit()
        self._archive_cache.pop(mid, None)
        self._changed()
        self.log(f"expanded #{mid} from archive")
        return True

    def compress_stale(self, *, at: datetime | None = None, dry: bool = False, after_days: float | None = None,
                       min_chars: int | None = None) -> dict[str, Any]:
        """Nightly: memories not recalled for N days (default 10) become a ~20% keyword gist. The full original
        moves to memory_archive (verified by SHA-256 before the hot row changes; never deleted). The embedding
        is untouched, so the neuron can still fire; recall expands it back. Core/identity, pinned, seed,
        the user's taught words and the assistant's own notes are exempt."""
        import hashlib
        at = at or now_dt()
        days = float(after_days if after_days is not None else self.c("memory_compress_after_days", 10))
        mn = int(min_chars if min_chars is not None else self.c("memory_compress_min_chars", 180))
        cutoff = at - timedelta(days=days)
        with self.lock:
            rows = self.db.execute(
                "SELECT m.id, m.text, m.why, m.topics, m.kind, m.source, m.pinned, m.created_at, m.last_seen_at, m.last_recalled_at,"
                " m.last_fired_at, s.last_reviewed_at, s.due_at FROM memories m LEFT JOIN research_srs s ON s.memory_id=m.id"
                " WHERE m.archived=0 AND IFNULL(m.compressed,0)=0").fetchall()
            alltext = self.db.execute("SELECT text FROM memories WHERE archived=0").fetchall()
        df: dict[str, int] = {}
        for r in alltext:
            for w in set(re.findall(r"[a-z0-9][a-z0-9'-]+", (r["text"] or "").lower())):
                df[w] = df.get(w, 0) + 1
        N = max(1, len(alltext))
        idf = {w: math.log(N / c) for w, c in df.items()}
        res = {"dry": dry, "after_days": days, "as_of": iso(at), "candidates": 0, "compressed": 0, "exempt": 0,
               "too_short": 0, "quiz_due_soon": 0, "chars_before": 0, "chars_after": 0, "saved_chars": 0, "ids": []}
        soon = iso(at + timedelta(days=2))
        for r in rows:
            refs = [parse_iso(r[k]) for k in ("created_at", "last_seen_at", "last_recalled_at", "last_fired_at", "last_reviewed_at")]
            ref = max([x for x in refs if x] or [at])
            if ref > cutoff:
                continue
            res["candidates"] += 1
            if (r["kind"] or "fact") in ("core", "core_candidate") or r["pinned"] or r["source"] in ("seed", "taught", "assistant_note"):
                res["exempt"] += 1
                continue
            if r["due_at"] and r["due_at"] <= soon:
                res["quiz_due_soon"] += 1
                continue
            full, why = r["text"] or "", r["why"] or ""
            if len(full) < mn:
                res["too_short"] += 1
                continue
            gist = keyword_gist(full, idf, stop=STOP, topics=r["topics"] or "")
            if not gist or len(gist) > 0.6 * len(full):
                res["too_short"] += 1
                continue
            res["chars_before"] += len(full) + len(why)
            res["chars_after"] += len(gist)
            res["compressed"] += 1
            if len(res["ids"]) < 2000:
                res["ids"].append(int(r["id"]))
            if dry:
                continue
            sha = hashlib.sha256((full + "\x00" + why).encode()).hexdigest()
            with self.lock:
                cur = self.db.execute(
                    "INSERT INTO memory_archive(memory_id,text,why,sha256,gist,orig_chars,archived_at) VALUES(?,?,?,?,?,?,?)",
                    (r["id"], full, why, sha, gist, len(full) + len(why), iso(at)))
                back = self.db.execute("SELECT text, why FROM memory_archive WHERE id=?", (cur.lastrowid,)).fetchone()
                ok = back is not None and hashlib.sha256((back["text"] + "\x00" + (back["why"] or "")).encode()).hexdigest() == sha
                if not ok:
                    self.db.rollback()
                    self.log(f"compress #{r['id']}: archive verify failed, left as is")
                    res["compressed"] -= 1
                    continue
                self.db.execute("UPDATE memories SET text=?, why='', compressed=1 WHERE id=? AND text=?", (gist, r["id"], full))
                self.db.commit()
        res["saved_chars"] = res["chars_before"] - res["chars_after"]
        if not dry and res["compressed"]:
            self._archive_cache.clear()
            self._changed()
        self.log(f"compress_stale dry={int(dry)} compressed={res['compressed']} saved_chars={res['saved_chars']}")
        return res

    def backfill_emoji(self) -> int:
        """Give every memory that already contains a 3-emoji code its trigger."""
        n = 0
        with self.lock:
            rows = self.db.execute("SELECT id, text FROM memories WHERE IFNULL(emoji,'')=''").fetchall()
            for r in rows:
                code = first_emoji_code(r["text"] or "")
                if code:
                    self.db.execute("UPDATE memories SET emoji=? WHERE id=?", (code, r["id"]))
                    n += 1
            self.db.commit()
        if n:
            self._changed()
        return n

    def set_emoji(self, mid: int, code: str) -> bool:
        """Attach a 3-emoji palace code to a memory: typing those emoji fires it directly.

        Returns False when the code is not a valid palace address or the memory does not exist.
        """
        c = validate_code(code or "")
        if not c:
            return False
        with self.lock:
            cur = self.db.execute("UPDATE memories SET emoji=? WHERE id=?", (c, mid))
            if cur.rowcount < 1:
                self.db.rollback()
                return False
            self.db.commit()
        self._changed()
        return True

    def backfill_palace(self, *, overwrite: bool = False) -> int:
        """Tag live personal (non-research, non-test) memories with a 3-slot palace code."""
        n = 0
        with self.lock:
            rows = self.db.execute(
                "SELECT id, text, topics, emotion, kind, source, category, test, archived, emoji "
                "FROM memories"
            ).fetchall()
            for r in rows:
                if not is_personal_memory(kind=r["kind"] or "fact", source=r["source"] or "",
                                          test=int(r["test"] or 0), archived=int(r["archived"] or 0)):
                    continue
                if not overwrite and validate_code(r["emoji"] or ""):
                    continue
                code = classify_personal_memory(
                    r["text"] or "", r["topics"] or "", r["emotion"] or "neutral",
                    r["kind"] or "fact", r["source"] or "", r["category"] or "",
                )
                if code and code != (r["emoji"] or ""):
                    self.db.execute("UPDATE memories SET emoji=? WHERE id=?", (code, r["id"]))
                    n += 1
            if n:
                self.db.commit()
        if n:
            self._changed()
        return n

    def flag_junk(self, *, write: bool = True) -> list[dict[str, Any]]:
        """Count/flag (never delete) existing chat facts that the strict extractor would now reject."""
        with self.lock:
            rows = self.db.execute("SELECT id, text, source, test, compressed FROM memories WHERE archived=0 AND kind='fact' "
                                   "AND source IN ('chat','import')").fetchall()
        out = []
        for r in rows:
            full = (self._archive_text(int(r["id"]))[0] if r["compressed"] else "") or r["text"]
            why = junk_reason(full)
            if why:
                out.append({"id": r["id"], "test": r["test"], "reason": why, "text": full[:140]})
        if write:
            with self.lock:
                for x in out:
                    self.db.execute("UPDATE memories SET junk_flag=? WHERE id=?", (x["reason"], x["id"]))
                self.db.commit()
        return out

    @staticmethod
    def _fmt_recall(m: dict[str, Any], tier: str, link: str = "") -> str:
        bits = ["Memory from " + (when_label(m.get("created_at")) or m.get("created_at", "")[:10])]
        if m.get("emotion") and m["emotion"] != "neutral":
            bits.append(m["emotion"])
        eco = display_code(m.get("emoji") or "") or validate_code(m.get("emoji") or "")
        if eco:
            desc = describe_code(eco)
            bits.append(f"{eco} {desc}" if desc else eco)
        if link:
            bits.append(f"linked by {link.replace('_', ' ')}")
        elif tier == "long-term":
            bits.append("old memory")
        why = f" Why it matters: {m['why'].strip()}" if m.get("why") else ""
        text = m["text"].strip()
        if m.get("source") == "taught":
            text = f"The user told you: \"{text}\""
        elif m.get("source") == "assistant_note":
            text = f"From your own note (not something the user said): {text}"
        elif m.get("source") == "web" or (m.get("kind") or "") == "research_fact":
            src = (m.get("source_title") or m.get("source_url") or "a web page")[:120]
            text = f"From your research (source: {src}, {m.get('trust') or 'weak'}): {text}"
        return f"- [{' · '.join(b for b in bits if b)}] {text}{why}\n"

    # ------------------------------------------------------- pending queue
    def enqueue(self, kind: str, payload: dict[str, Any], test: bool = False) -> None:
        with self.lock:
            self.db.execute("INSERT INTO pending(kind,payload,created_at,test) VALUES(?,?,?,?)",
                            (kind, json.dumps(payload, ensure_ascii=False), iso(), 1 if test else 0))
            self.db.commit()

    def pending_count(self, kinds: tuple[str, ...] | None = None) -> int:
        with self.lock:
            if kinds:
                ph = ",".join("?" * len(kinds))
                return self.db.execute(f"SELECT COUNT(*) n FROM pending WHERE kind IN ({ph})", kinds).fetchone()["n"]
            return self.db.execute("SELECT COUNT(*) n FROM pending").fetchone()["n"]

    def process_cheap(self) -> int:
        """Pending work that needs no LLM: recall bookkeeping and topic reinforcement."""
        done = 0
        with self.lock:
            rows = self.db.execute("SELECT * FROM pending WHERE kind IN ('recalled','reinforce','hebbian','fired') ORDER BY id LIMIT 50").fetchall()
        for r in rows:
            p = json.loads(r["payload"])
            try:
                if r["kind"] == "recalled":
                    ids = p.get("ids") or []
                    for mid in ids:
                        self.reinforce(mid, 0.1, recalled=True)
                    # weak or linked recalls are counted but do not refresh or strengthen (no feedback loops)
                    for mid in (p.get("linked") or []) + (p.get("weak") or []):
                        with self.lock:
                            self.db.execute("UPDATE memories SET recall_count=recall_count+1, last_recalled_at=? WHERE id=?", (iso(), mid))
                            self.db.commit()
                    # Hebbian: memories recalled together get a stronger 'related' path
                    allids = list(ids)
                    with self.lock:
                        for i, a in enumerate(allids[:6]):
                            for b in allids[i + 1 : 6]:
                                self._link(min(a, b), max(a, b), "related", 0.1, add=True)
                        self.db.commit()
                elif r["kind"] == "reinforce":
                    self._reinforce_from_text(p.get("text") or "", bool(r["test"]))
                elif r["kind"] == "hebbian":
                    self.brain.hebbian(p.get("ids") or [], at=iso())
                elif r["kind"] == "fired":
                    t = iso()
                    for mid in p.get("ids") or []:
                        with self.lock:
                            row = self.db.execute("SELECT compressed FROM memories WHERE id=?", (mid,)).fetchone()
                            self.db.execute("UPDATE memories SET last_fired_at=? WHERE id=?", (t, mid))
                            self.db.commit()
                        if row is not None and row["compressed"]:
                            self.expand_memory(int(mid))
            except Exception as exc:
                self.log(f"cheap job {r['id']} failed: {exc}")
            with self.lock:
                self.db.execute("DELETE FROM pending WHERE id=?", (r["id"],))
                self.db.commit()
            done += 1
        try:
            self.brain.warm()  # keep the neuron graph fresh off the chat path
        except Exception as exc:
            self.log(f"graph warm failed: {exc}")
        return done

    def _reinforce_from_text(self, text: str, test: bool) -> list[int]:
        """The user mentioned something again: strengthen matching memories and their topic path."""
        if not text.strip():
            return []
        vec = self.embedder.embed([text[:1500]])[0]
        hits = [m for sim, m in self._nearest(vec, 1 if test else 0, k=6)
                if sim >= float(self.c("memory_reinforce_sim", 0.78))]
        for m in hits:
            self.reinforce(m["id"], 0.3)
        self.log(f"reinforce from message test={int(test)} hits={[m['id'] for m in hits]}")
        return [m["id"] for m in hits]

    def next_llm_job(self) -> sqlite3.Row | None:
        with self.lock:
            return self.db.execute(
                "SELECT * FROM pending WHERE kind IN ('extract','enrich','summarise') AND attempts < 3 "
                "ORDER BY (kind='enrich') DESC, (kind='extract' AND json_extract(payload,'$.import')=1) ASC, id LIMIT 1"
            ).fetchone()

    def run_llm_job(self, row: sqlite3.Row, generate: Callable[[str, str, int], str | None]) -> str:
        """generate(system, user, max_tokens) -> text or None if the model isn't available."""
        p = json.loads(row["payload"])
        test = bool(row["test"])
        kind = row["kind"]
        with self.lock:
            self.db.execute("UPDATE pending SET attempts=attempts+1 WHERE id=?", (row["id"],))
            self.db.commit()
        try:
            if kind == "enrich":
                res = self._enrich(p, generate)
            elif kind == "extract":
                res = self._extract(p, test, generate)
            else:
                res = self._summarise(p, generate)
        except Exception as exc:
            self.log(f"llm job {row['id']} {kind} failed: {exc}")
            return "failed"
        if res == "unavailable":
            with self.lock:
                self.db.execute("UPDATE pending SET attempts=attempts-1 WHERE id=?", (row["id"],))
                self.db.commit()
            return res
        with self.lock:
            self.db.execute("DELETE FROM pending WHERE id=?", (row["id"],))
            self.db.commit()
        return res

    def _enrich(self, p: dict[str, Any], generate) -> str:
        m = self.get(int(p["id"]))
        if not m:
            return "gone"
        out = generate(ENRICH_SYSTEM, f"Fact: {m['text']}", 200)
        if out is None:
            return "unavailable"
        j = extract_json(out) or {}
        fields: dict[str, Any] = {}
        if j.get("topics"):
            fields["topics"] = norm_topics(j["topics"])
        if j.get("emotion"):
            fields["emotion"] = j["emotion"]
        if not m.get("why") and j.get("why"):
            fields["why"] = str(j["why"])[:300]
        if "intensity" in j:
            try:
                fields["intensity"] = float(j["intensity"])
            except Exception:
                pass
        if p.get("classify") and j.get("behaviour") is True and str(j.get("rule") or "").strip():
            cat = str(j.get("category") or "style").lower()
            fields.update({"kind": "core", "category": cat if cat in CORE_CATEGORIES else "style",
                           "core_text": str(j["rule"]).strip()[:200], "strength": 4.0,
                           "_reason": f"the user taught a behaviour rule (#{m['id']})"})
        if fields:
            self.update(m["id"], fields)
            if "topics" in fields:
                with self.lock:
                    self._upsert_topics(fields["topics"], 1.0)
                    self.db.execute("UPDATE memories SET enriched=1 WHERE id=?", (m["id"],))
                    self.db.commit()
        m2 = self.get(m["id"]) or m
        if m2 and is_personal_memory(kind=m2.get("kind") or "fact", source=m2.get("source") or "",
                                     test=int(m2.get("test") or 0), archived=int(m2.get("archived") or 0)):
            if not validate_code(m2.get("emoji") or ""):
                code = classify_personal_memory(
                    m2.get("text") or "", m2.get("topics") or "", m2.get("emotion") or "neutral",
                    m2.get("kind") or "fact", m2.get("source") or "", m2.get("category") or "",
                )
                if code:
                    with self.lock:
                        self.db.execute("UPDATE memories SET emoji=? WHERE id=?", (code, m["id"]))
                        self.db.commit()
                    self._changed()
        self.log(f"enrich #{m['id']} -> {fields}")
        return "ok"

    def _extract(self, p: dict[str, Any], test: bool, generate) -> str:
        turns = p.get("turns") or []
        if not turns:
            return "empty"
        excerpt = []
        for t in turns:
            u = (t.get("user") or "").strip()[:2500]
            a = (t.get("assistant") or "").strip()[:1200]
            excerpt.append(f"[{t.get('day','')} {t.get('time','')}]\nUser: {u}\nAssistant: {a}")
        excerpt_text = "\n\n".join(excerpt)
        strict = bool(self.c("memory_strict_extract", True))
        if strict and all(is_chatter(t.get("user") or "") for t in turns):
            self.log(f"extract: skipped chatter ({(turns[0].get('user') or '')[:40]!r})")
            return "skipped chatter"
        qv = self.embedder.embed([" ".join((t.get("user") or "") for t in turns)[:1500]])[0]
        near = self._nearest(qv, 1 if test else 0, k=6)
        existing = "\n".join(f"#{m['id']}: {m['text']}" for _s, m in near) or "(none)"
        out = generate(STRICT_EXTRACT_SYSTEM if strict else EXTRACT_SYSTEM,
                       f"EXISTING memories:\n{existing}\n\nCONVERSATION:\n{excerpt_text}", 450)
        if out is None:
            return "unavailable"
        j = extract_json(out) or {}
        cands = (j.get("memories") or [])[: (2 if strict else 3)]
        created_at = p.get("created_at")
        new_ids: list[int] = []
        for c in cands:
            fact = str(c.get("fact") or "").strip()
            if len(fact) < 8:
                continue
            if strict:
                jr = junk_reason(fact)
                if not jr:
                    # grounding: a fact about the user must sit closer to what the user wrote than to the assistant's reply
                    u_txt = " ".join((t.get("user") or "") for t in turns)[:1500]
                    a_txt = " ".join((t.get("assistant") or "") for t in turns)[:1500]
                    if u_txt.strip() and a_txt.strip():
                        fv, uv, av = self.embedder.embed([fact, u_txt, a_txt])
                        if float(fv @ av) > float(fv @ uv) + 0.05:
                            jr = "came from the assistant's reply, not the user's words"
                if jr:
                    self.log(f"extract: rejected junk ({jr}): {fact[:80]}")
                    continue
            vec = self.embedder.embed([fact])[0]
            best = self._nearest(vec, 1 if test else 0, k=1)
            same = c.get("same_as")
            target = None
            if best and best[0][0] >= float(self.c("memory_dedupe_sim", 0.87)):
                target = best[0][1]
            elif same is not None:
                try:
                    sid = int(str(same).lstrip("#"))
                except Exception:
                    sid = None
                for _s, m in near:
                    if sid is not None and m["id"] == sid:
                        emb = self._emb_of(sid)
                        if emb and float(self.np.frombuffer(emb, dtype=self.np.float32) @ vec) >= 0.74:
                            target = m
            if target is not None:
                self.reinforce(target["id"], 0.4)
                fields: dict[str, Any] = {}
                if not target.get("why") and c.get("why"):
                    fields["why"] = str(c["why"])[:300]
                merged = norm_topics(norm_topics(target.get("topics") or "") + norm_topics(c.get("topics")))
                if merged != norm_topics(target.get("topics") or ""):
                    fields["topics"] = merged
                if fields:
                    self.update(target["id"], fields)
                new_ids.append(target["id"])
                self.log(f"extract: merged into #{target['id']} ({fact[:60]})")
                continue
            try:
                inten = float(c.get("intensity") or 0.3)
            except Exception:
                inten = 0.3
            try:
                val = float(c.get("valence")) if c.get("valence") is not None else None
            except Exception:
                val = None
            mid = self.add_memory(fact, source=p.get("source") or "chat", why=str(c.get("why") or "")[:300],
                                  topics=c.get("topics"), emotion=c.get("emotion"), valence=val, intensity=inten,
                                  created_at=created_at, test=test, enriched=True,
                                  emoji=str(c.get("emoji") or ""))
            new_ids.append(mid)
            if c.get("behaviour") is True and str(c.get("rule") or "").strip():
                day = (created_at or iso())[:10]
                self.add_core_candidate(str(c["rule"]).strip()[:200], str(c.get("category") or "style"), day, mid, test)
        # memories born from the same moment are linked
        with self.lock:
            for i, a in enumerate(new_ids):
                for b in new_ids[i + 1 :]:
                    self._link(min(a, b), max(a, b), "related", 0.8)
            self.db.commit()
        return f"ok {new_ids}"

    def _emb_of(self, mid: int) -> bytes:
        with self.lock:
            r = self.db.execute("SELECT embedding FROM memories WHERE id=?", (mid,)).fetchone()
        return r["embedding"] if r else b""

    def _summarise(self, p: dict[str, Any], generate) -> str:
        ids = [int(x) for x in p.get("ids") or []]
        with self.lock:
            ph = ",".join("?" * len(ids)) or "NULL"
            rows = self.db.execute(f"SELECT * FROM memories WHERE id IN ({ph}) AND archived=0", ids).fetchall()
        if len(rows) < 3:
            return "skip"
        body = "\n".join(f"- ({r['created_at'][:10]}) {r['text']}" + (f" Why: {r['why']}" if r['why'] else "") for r in rows)
        out = generate(SUMMARY_SYSTEM, f"Topic: {p.get('topic')}\n{body}", 220)
        if out is None:
            return "unavailable"
        text = out.strip().strip('"')
        if len(text) < 10:
            return "skip"
        test = bool(rows[0]["test"])
        mid = self.add_memory(text, source="summary", topics=[p.get("topic") or ""],
                              why=f"Pattern kept from {len(rows)} faded memories about {p.get('topic')}.",
                              strength=1.5, test=test, enriched=True, summary_of=",".join(str(r["id"]) for r in rows))
        with self.lock:
            for r in rows:
                self.db.execute("UPDATE memories SET archived=1, updated_at=? WHERE id=?", (iso(), r["id"]))
                self._link(mid, int(r["id"]), "summary_of", 1.0)
            self.db.commit()
            self._changed()
        self.log(f"summarised {ids} -> #{mid}")
        return f"ok #{mid}"

    # ---------------------------------------------------- consolidation
    def consolidate(self, *, at: datetime | None = None, test_only: bool = False) -> dict[str, Any]:
        """Nightly: decay unused chat memories, refresh tiers, queue summaries of faded clusters."""
        at = at or now_dt()
        decayed = 0
        tiers: dict[str, int] = {}
        groups: dict[tuple[str, int], list[int]] = {}
        last = parse_iso(self.meta_get("last_consolidation")) if not test_only else None
        days_since = 1.0 if last is None else max(0.0, min(30.0, (at - last).total_seconds() / 86400.0))
        with self.lock:
            rows = self.db.execute("SELECT * FROM memories WHERE archived=0" + (" AND test=1" if test_only else "")).fetchall()
            for r in rows:
                m = {k: r[k] for k in r.keys() if k != "embedding"}
                ref = parse_iso(m.get("last_seen_at")) or parse_iso(m["created_at"]) or at
                idle_days = (at - ref).total_seconds() / 86400.0
                s = float(m["strength"] or 0)
                if not m["pinned"] and idle_days > 7 and days_since > 0:
                    floor = 1.0 if m["source"] == "taught" else 0.2
                    rate = 0.995 if m["source"] == "taught" else 0.98
                    ns = max(floor, s * (rate ** days_since))
                    if ns < s - 1e-6:
                        decayed += 1
                        s = ns
                m["strength"] = s
                tier = self.tier_for(m, at)
                tiers[tier] = tiers.get(tier, 0) + 1
                self.db.execute("UPDATE memories SET strength=?, tier=? WHERE id=?", (s, tier, m["id"]))
                if (m["source"] in ("chat", "import", "file") and not m["pinned"] and idle_days > float(self.c("memory_summarise_after_days", 60))
                        and self.activation(m, at) < 0.08):
                    tps = norm_topics(m["topics"] or "")
                    if tps:
                        groups.setdefault((tps[0], int(m["test"] or 0)), []).append(int(m["id"]))
            self.db.commit()
            self._changed()
        sleep_res: dict[str, Any] = {}
        comp_res: dict[str, Any] = {}
        if not test_only:
            try:
                sleep_res = self.brain.sleep(at, days_since, merge_kinds=tuple(self.c("memory_merge_kinds", ["research_fact"])),
                                             merge_sim=float(self.c("memory_merge_sim", 0.97)))
            except Exception as exc:
                self.log(f"sleep failed: {exc}")
            if self.c("memory_compress_enabled", True):
                try:
                    comp_res = self.compress_stale(at=at)
                    comp_res.pop("ids", None)
                except Exception as exc:
                    self.log(f"compress failed: {exc}")
        queued = 0
        for (topic, test), ids in groups.items():
            if len(ids) >= 3:
                self.enqueue("summarise", {"topic": topic, "ids": ids[:12]}, test=bool(test))
                queued += 1
        promoted = self.promote_candidates(test_only=test_only)
        if not test_only:
            self.meta_set("last_consolidation", iso(at))
        self.export_all()
        res = {"decayed": decayed, "tiers": tiers, "summaries_queued": queued, "core_promoted": promoted,
               "sleep": sleep_res, "compress": comp_res}
        self.log(f"consolidate {res}")
        return res

    # ------------------------------------------------------- core personality
    def seed_core(self) -> int:
        if self.meta_get("seeded_core") == "1":
            return 0
        n = 0
        for cat, text in CORE_SEED:
            mid = self.add_memory(text, source="seed", topics=["personality", cat], emotion="calm", strength=4.0,
                                  enriched=True, why="Part of the assistant's core personality (seed).")
            with self.lock:
                self.db.execute("UPDATE memories SET kind='core', category=? WHERE id=?", (cat, mid))
                self.db.commit()
            n += 1
        self._changed()
        self.meta_set("seeded_core", "1")
        self.snapshot_core("seeded core personality")
        return n

    def add_core_candidate(self, rule: str, category: str, day: str, evidence_id: int | None, test: bool) -> int:
        """Behaviour patterns form slowly: a candidate needs evidence on several different days."""
        vec = self.embedder.embed([rule])[0]
        self._load_cache()
        best, best_sim = None, 0.0
        for i, m in enumerate(self._rows):
            if int(m.get("test") or 0) != int(test) or (m.get("kind") or "fact") not in ("core", "core_candidate"):
                continue
            sim = float(self._mat[i] @ vec)
            if sim > best_sim:
                best, best_sim = m, sim
        if best is not None and best_sim >= float(self.c("memory_core_merge_sim", 0.82)):
            days = sorted(set(filter(None, (best.get("evidence_days") or "").split(","))) | {day})
            with self.lock:
                self.db.execute("UPDATE memories SET evidence_days=?, last_seen_at=? WHERE id=?", (",".join(days), iso(), best["id"]))
                self.db.commit()
                self._changed()
            if (best.get("kind") or "") == "core":
                self.reinforce(best["id"], 0.2)
            self.log(f"core candidate merged into #{best['id']} days={days}")
            return int(best["id"])
        cat = category.lower() if category.lower() in CORE_CATEGORIES else "style"
        mid = self.add_memory(rule, source="pattern", topics=["personality", cat], emotion="neutral", strength=1.0,
                              enriched=True, test=test, why="A pattern in how the user wants the assistant to behave; becomes core if it shows up on several days.")
        with self.lock:
            self.db.execute("UPDATE memories SET kind='core_candidate', category=?, evidence_days=? WHERE id=?", (cat, day, mid))
            if evidence_id:
                self._link(evidence_id, mid, "evidence", 1.0)
            self.db.commit()
            self._changed()
        return mid

    def promote_candidates(self, test_only: bool = False) -> list[int]:
        need = int(self.c("memory_core_min_days", 3))
        promoted = []
        with self.lock:
            rows = self.db.execute("SELECT id, evidence_days FROM memories WHERE kind='core_candidate' AND archived=0"
                                   + (" AND test=1" if test_only else "")).fetchall()
            for r in rows:
                days = set(filter(None, (r["evidence_days"] or "").split(",")))
                if len(days) >= need:
                    self.db.execute("UPDATE memories SET kind='core', strength=MAX(strength, 3.0), updated_at=? WHERE id=?", (iso(), r["id"]))
                    promoted.append(int(r["id"]))
            self.db.commit()
            self._changed()
        if promoted:
            self.snapshot_core(f"promoted patterns {promoted}")
        return promoted

    def core_items(self, test: bool = False) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM memories WHERE kind='core' AND archived=0 AND test=?", (1 if test else 0,)).fetchall()
        items = [self.public(r) for r in rows]
        order = {c: i for i, c in enumerate(CORE_CATEGORIES)}
        items.sort(key=lambda m: (order.get(m.get("category") or "style", 9), -(m.get("pinned") or 0), m["id"]))
        return items

    def core_profile(self, test: bool = False) -> str:
        """Compact personality block (~250 tokens), always loaded. Stable text => prompt cache stays warm."""
        items = self.core_items(test)
        budget = int(self.c("memory_profile_chars", 1100))
        ranked = sorted(items, key=lambda m: (-(m.get("pinned") or 0), -(1 if m.get("source") == "taught" else 0), -float(m.get("strength") or 0)))
        keep: set[int] = set()
        used = 0
        for m in ranked:
            line = (m.get("core_text") or m["text"]).strip()
            if used + len(line) + 3 > budget and keep:
                continue
            keep.add(m["id"])
            used += len(line) + 3
        lines = []
        for m in items:
            if m["id"] in keep:
                lines.append(f"- {(m.get('core_text') or m['text']).strip()}")
        return "\n".join(lines)

    def snapshot_core(self, reason: str, test: bool = False) -> None:
        if test:
            return
        block = self.core_profile()
        with self.lock:
            last = self.db.execute("SELECT block FROM core_versions ORDER BY id DESC LIMIT 1").fetchone()
            if last is not None and last["block"] == block:
                return
            items = [{"text": m["text"], "core_text": m.get("core_text") or "", "category": m.get("category") or "",
                      "pinned": m.get("pinned") or 0, "source": m.get("source")} for m in self.core_items()]
            self.db.execute("INSERT INTO core_versions(created_at, reason, block, items) VALUES(?,?,?,?)",
                            (iso(), reason, block, json.dumps(items, ensure_ascii=False)))
            self.db.commit()

    def core_versions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute("SELECT id, created_at, reason, block FROM core_versions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def restore_core_version(self, vid: int) -> bool:
        with self.lock:
            r = self.db.execute("SELECT items FROM core_versions WHERE id=?", (vid,)).fetchone()
        if r is None:
            return False
        items = json.loads(r["items"] or "[]")
        with self.lock:
            self.db.execute("UPDATE memories SET archived=1, updated_at=? WHERE kind='core' AND test=0", (iso(),))
            self.db.commit()
            self._changed()
        for it in items:
            with self.lock:
                ex = self.db.execute("SELECT id FROM memories WHERE kind='core' AND test=0 AND text=?", (it["text"],)).fetchone()
            if ex is not None:
                with self.lock:
                    self.db.execute("UPDATE memories SET archived=0, core_text=?, category=?, pinned=? WHERE id=?",
                                    (it.get("core_text") or "", it.get("category") or "style", it.get("pinned") or 0, ex["id"]))
                    self.db.commit()
                    self._changed()
                continue
            mid = self.add_memory(it["text"], source=it.get("source") or "restored", topics=["personality", it.get("category") or "style"],
                                  strength=4.0, enriched=True, why="Restored from an earlier version of the core personality.")
            with self.lock:
                self.db.execute("UPDATE memories SET kind='core', category=?, core_text=?, pinned=? WHERE id=?",
                                (it.get("category") or "style", it.get("core_text") or "", it.get("pinned") or 0, mid))
                self.db.commit()
                self._changed()
        self.snapshot_core(f"restored version {vid}")
        return True

    # ------------------------------------------------------------ anti-repetition
    @staticmethod
    def _phrase_lines(text: str) -> list[str]:
        out = []
        for raw in re.split(r"\n+|(?<=[.!?])\s+", text or ""):
            t = re.sub(r"[*_`>#\"“”]", "", raw).strip().strip("—-–:").strip()
            norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", t.lower().replace("’", "'"))).strip()
            if len(norm.split()) >= 3 and len(norm) <= 120:
                out.append((norm, t))
        return out

    def record_reply(self, text: str, test: bool = False) -> None:
        if test:
            return
        t = iso()
        seen = set()
        with self.lock:
            for norm, _orig in self._phrase_lines(text):
                if norm in seen:
                    continue
                seen.add(norm)
                self.db.execute(
                    "INSERT INTO phrases(phrase,count,first_seen,last_seen) VALUES(?,1,?,?) "
                    "ON CONFLICT(phrase) DO UPDATE SET count=count+1, last_seen=excluded.last_seen", (norm, t, t))
            self.db.commit()

    def avoid_phrases(self, recent_replies: list[str], max_items: int = 10, mode: str = "openers") -> list[str]:
        """Openers and lines the assistant has already used more than once recently, to steer away from them."""
        counts: dict[str, int] = {}
        orig: dict[str, str] = {}
        openers: dict[str, int] = {}
        for r in recent_replies[-12:]:
            lines = self._phrase_lines(r)
            if lines:
                op = " ".join(lines[0][0].split()[:4])
                openers[op] = openers.get(op, 0) + 1
            for norm, o in set(lines):
                counts[norm] = counts.get(norm, 0) + 1
                orig.setdefault(norm, o)
        if mode == "off":
            return []
        picks: list[str] = []
        if mode == "openers":
            # Only repeated openers: quoting whole catchphrases back can prime the model to say them again.
            for op, n in sorted(openers.items(), key=lambda kv: -kv[1]):
                if n >= 2:
                    picks.append(op.capitalize() + " …")
            first_words: dict[str, int] = {}
            for r in recent_replies[-12:]:
                w = re.findall(r"[\w']+", (r or "").replace("’", "'"))
                if w:
                    first_words[w[0].lower()] = first_words.get(w[0].lower(), 0) + 1
            for w, n in sorted(first_words.items(), key=lambda kv: -kv[1]):
                if n >= 3:
                    picks.append(w.capitalize() + " …")
            return list(dict.fromkeys(picks))[:6]
        for norm, n in sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0]))):
            if n >= 2:
                picks.append(orig[norm])
        for op, n in sorted(openers.items(), key=lambda kv: -kv[1]):
            if n >= 2:
                picks.append(op.capitalize() + " …")
        cutoff = iso(now_dt() - timedelta(days=7))
        with self.lock:
            rows = self.db.execute("SELECT phrase FROM phrases WHERE count>=3 AND last_seen>=? ORDER BY count DESC LIMIT 10", (cutoff,)).fetchall()
        for r in rows:
            picks.append(r["phrase"])
        out: list[str] = []
        seen_norm: set[str] = set()
        for p in picks:
            n = re.sub(r"[^\w\s]", "", p.lower())[:60]
            if n in seen_norm or any(n in s2 or s2 in n for s2 in seen_norm):
                continue
            seen_norm.add(n)
            out.append(p[:90])
            if len(out) >= max_items:
                break
        return out

    def seed_phrases_from(self, replies: list[str]) -> None:
        if self.meta_get("seeded_phrases") == "1":
            return
        for r in replies:
            self.record_reply(r)
        self.meta_set("seeded_phrases", "1")

    # ---------------------------------------------------------- exports
    def export_taught(self) -> None:
        with self.lock:
            rows = self.db.execute(
                "SELECT text, created_at, why FROM memories WHERE source='taught' AND test=0 AND archived=0 ORDER BY created_at, id"
            ).fetchall()
        lines = ["# Taught memory", "",
                 "Facts the user has taught the assistant. Load them into every new chat.",
                 "(This file is an export of memory/nix_brain.db.)", ""]
        for r in rows:
            dt = parse_iso(r["created_at"]) or now_dt()
            lines.append(f"- ({dt.strftime('%Y-%m-%d %H:%M')} {TZ_NAME}) {r['text']}")
        body = "\n".join(lines) + "\n"
        try:
            if not self.taught_path.is_file() or self.taught_path.read_text(encoding="utf-8") != body:
                self.taught_path.write_text(body, encoding="utf-8")
        except Exception as exc:
            self.log(f"export taught failed: {exc}")

    def export_map(self) -> None:
        with self.lock:
            rows = self.db.execute("SELECT * FROM memories WHERE test=0 AND archived=0").fetchall()
            chains = self.db.execute(
                "SELECT chain_id, COUNT(*) n FROM memories WHERE test=0 AND archived=0 GROUP BY chain_id HAVING n>1"
            ).fetchall()
        at = now_dt()
        mems = [self._expanded({k: r[k] for k in r.keys() if k != "embedding"}) for r in rows]
        by_topic: dict[str, list[dict[str, Any]]] = {}
        for m in mems:
            tps = norm_topics(m["topics"] or "") or ["(no topic)"]
            by_topic.setdefault(tps[0], []).append(m)
        out = [
            "# N.I.X. Memory Map", "",
            f"Exported {at.strftime('%Y-%m-%d %H:%M')} {TZ_NAME} from the local memory database (memory/nix_brain.db).",
            f"{len(mems)} memories, {len(by_topic)} topics. Strength grows when a topic comes up again; "
            "tier shows how easily it is recalled (core/recent = always or easily, working = when related, long-term = only when clearly triggered).",
            "",
        ]
        prof = self.core_profile()
        if prof:
            out += ["## Core personality (always loaded)", "", prof, ""]
        for topic in sorted(by_topic, key=lambda t: -sum(float(m["strength"] or 0) for m in by_topic[t])):
            items = sorted(by_topic[topic], key=lambda m: -self.activation(m, at))
            out.append(f"## {topic}")
            out.append("")
            for m in items:
                emo = m["emotion"] or "neutral"
                tier = self.tier_for(m, at)
                pin = " · pinned" if m["pinned"] else ""
                out.append(f"- **{m['text'].strip()}**")
                if m["why"]:
                    out.append(f"  - Why it matters: {m['why'].strip()}")
                out.append(
                    f"  - {emo} · strength {float(m['strength']):.1f} · {tier}{pin} · {m['source']} · "
                    f"since {m['created_at'][:10]} · recalled {m['recall_count']}× · mentioned {m['mention_count']}×"
                )
            out.append("")
        if chains:
            out.append("## Memory chains (taught in sequence)")
            out.append("")
            for ch in chains:
                with self.lock:
                    seq = self.db.execute("SELECT text FROM memories WHERE chain_id=? AND test=0 ORDER BY created_at, id", (ch["chain_id"],)).fetchall()
                out.append(" → ".join(s["text"].strip()[:80] for s in seq))
                out.append("")
        body = "\n".join(out) + "\n"

        def _strip(b: str) -> str:
            return "\n".join(l for l in b.splitlines() if not l.startswith("Exported "))

        try:
            if not self.map_path.is_file() or _strip(self.map_path.read_text(encoding="utf-8")) != _strip(body):
                self.map_path.write_text(body, encoding="utf-8")
        except Exception as exc:
            self.log(f"export map failed: {exc}")

    def export_all(self) -> None:
        self.export_taught()
        self.export_map()
        self._dirty_export = False

    # ----------------------------------------------------------- import
    def import_taught_md(self, path: Path) -> int:
        if self.meta_get("imported_taught") == "1" or not path.is_file():
            return 0
        text = path.read_text(encoding="utf-8")
        entries: list[tuple[str, str]] = []
        cur_dt: str | None = None
        cur: list[str] = []
        pat = re.compile(r"^- \((\d{4}-\d{2}-\d{2} \d{2}:\d{2}) [^)]*\) ?(.*)$")
        for line in text.splitlines():
            mm = pat.match(line)
            if mm:
                if cur_dt is not None:
                    entries.append((cur_dt, "\n".join(cur).strip()))
                cur_dt, cur = mm.group(1), [mm.group(2)]
            elif cur_dt is not None:
                cur.append(line)
        if cur_dt is not None:
            entries.append((cur_dt, "\n".join(cur).strip()))
        n = 0
        prev = None
        for dts, body in entries:
            if not body:
                continue
            created = datetime.strptime(dts, "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
            mid = self.add_memory(body, source="taught", created_at=iso(created), chain_with=prev)
            self.enqueue("enrich", {"id": mid})
            prev = mid
            n += 1
        self.meta_set("imported_taught", "1")
        self.log(f"imported {n} taught facts from taught.md")
        return n

    def import_conversations(self, exchanges: list[dict[str, Any]], batch: int = 3) -> int:
        if self.meta_get("imported_conversations") == "1":
            return 0
        n = 0
        for i in range(0, len(exchanges), batch):
            chunk = exchanges[i : i + batch]
            self.enqueue("extract", {"turns": chunk, "import": 1, "source": "import",
                                     "created_at": f"{chunk[0]['day']}T{chunk[0].get('time','12:00:00')}"})
            n += 1
        self.meta_set("imported_conversations", "1")
        self.log(f"queued {n} import extraction batches from {len(exchanges)} past exchanges")
        return n

    # ------------------------------------------------------------ cleanup
    def purge_test(self) -> dict[str, int]:
        with self.lock:
            ids = [r["id"] for r in self.db.execute("SELECT id FROM memories WHERE test=1")]
            for mid in ids:
                self.db.execute("DELETE FROM links WHERE from_id=? OR to_id=?", (mid, mid))
            self.db.execute("DELETE FROM memories WHERE test=1")
            p = self.db.execute("DELETE FROM pending WHERE test=1").rowcount
            self.db.commit()
            self._changed()
        # topic weights are rebuilt from the remaining real memories
        self.rebuild_topics()
        self.export_all()
        return {"memories": len(ids), "pending": p}

    def rebuild_topics(self) -> None:
        with self.lock:
            rows = self.db.execute("SELECT topics, mention_count, source, created_at, last_seen_at FROM memories WHERE test=0").fetchall()
            self.db.execute("DELETE FROM topics")
            for r in rows:
                for t in norm_topics(r["topics"] or ""):
                    w = (2.0 if r["source"] == "taught" else 1.0) + 0.5 * max(0, int(r["mention_count"] or 1) - 1)
                    self.db.execute(
                        "INSERT INTO topics(name,weight,mentions,first_seen,last_seen) VALUES(?,?,?,?,?) "
                        "ON CONFLICT(name) DO UPDATE SET weight=weight+excluded.weight, mentions=mentions+excluded.mentions, "
                        "first_seen=MIN(first_seen, excluded.first_seen), last_seen=MAX(last_seen, excluded.last_seen)",
                        (t, w, int(r["mention_count"] or 1), r["created_at"], r["last_seen_at"] or r["created_at"]),
                    )
            self.db.commit()

    # ------------------------------------------ research facts + retrieval practice (spaced repetition)
    def add_research_fact(
        self,
        text: str,
        *,
        why: str = "",
        topics: Iterable[str] | str | None = None,
        source_url: str = "",
        source_title: str = "",
        trust: str = "weak",
        source_quote: str = "",
        emotion: str = "curiosity",
        intensity: float = 0.35,
        strength: float | None = None,
        test: bool = False,
    ) -> int:
        """Store a source-linked research fact. Rejects items with no quote or http(s) URL."""
        fact = (text or "").strip()
        url = (source_url or "").strip()
        quote = re.sub(r"\s+", " ", (source_quote or "").strip())
        if not fact:
            raise ValueError("research fact needs text")
        if not url.startswith(("http://", "https://")):
            raise ValueError("research fact needs an http(s) source URL")
        if len(quote) < 20:
            raise ValueError("research fact needs a short supporting quote from the source")
        trust = trust if trust in WEB_TRUST else "weak"
        if strength is None:
            strength = {"strong": 1.4, "lead": 1.1, "weak": 0.8}[trust]
        return self.add_memory(
            fact, source="web", why=(why or "")[:300], topics=topics, emotion=emotion or "curiosity",
            intensity=intensity, strength=strength, source_url=url, source_title=(source_title or "")[:300],
            trust=trust, source_quote=quote[:400], kind="research_fact", enriched=True, test=test,
        )


    def due_research_facts(self, limit: int = 30, *, include_test: bool = False) -> list[dict[str, Any]]:
        """Research facts with a quote that are due for retrieval practice (new items are due now)."""
        cap = max(1, min(200, int(limit)))
        now_s = iso()
        test_clause = "" if include_test else "AND m.test=0"
        sql = f"""
            SELECT m.*, s.ease, s.interval_days, s.reps, s.lapses, s.due_at AS srs_due,
                   s.last_result, s.last_reviewed_at
            FROM memories m
            LEFT JOIN research_srs s ON s.memory_id = m.id
            WHERE m.kind='research_fact' AND m.archived=0 {test_clause}
              AND IFNULL(m.source_quote,'') != '' AND IFNULL(m.source_url,'') != ''
              AND (s.due_at IS NULL OR s.due_at <= ?)
            ORDER BY CASE WHEN s.due_at IS NULL THEN 0 ELSE 1 END,
                     s.due_at ASC, CASE m.trust WHEN 'strong' THEN 0 WHEN 'lead' THEN 1 ELSE 2 END, m.id
            LIMIT ?
        """
        with self.lock:
            rows = self.db.execute(sql, (now_s, cap)).fetchall()
        out = []
        for r in rows:
            d = self._expanded(self.public(r))
            d["srs_ease"] = r["ease"]
            d["srs_interval"] = r["interval_days"]
            d["srs_reps"] = r["reps"]
            d["srs_lapses"] = r["lapses"]
            d["srs_due"] = r["srs_due"]
            d["last_result"] = r["last_result"]
            out.append(d)
        return out

    def apply_review(self, mid: int, correct: bool, *, similarity: float = 0.0,
                     question: str = "", answer: str = "", model_grade: str = "",
                     dry: bool = False) -> dict[str, Any]:
        """Record one retrieval-practice result. Correct strengthens the memory; a miss resets the interval."""
        item = self.get(mid)
        if item is None:
            raise ValueError(f"no memory {mid}")
        at = now_dt()
        day = at.strftime("%Y-%m-%d")
        with self.lock:
            row = self.db.execute("SELECT * FROM research_srs WHERE memory_id=?", (mid,)).fetchone()
        ease = float(row["ease"] if row else 2.5)
        reps = int(row["reps"] if row else 0)
        lapses = int(row["lapses"] if row else 0)
        if correct:
            reps += 1
            idx = min(reps - 1, len(SRS_INTERVALS) - 1)
            interval = SRS_INTERVALS[max(0, idx)]
            ease = min(3.0, ease + 0.05)
            result = "correct"
        else:
            reps = 0
            lapses += 1
            interval = SRS_INTERVALS[0]
            ease = max(1.3, ease - 0.2)
            result = "wrong"
        due = (at + timedelta(days=interval)).isoformat(timespec="seconds")
        if not dry:
            with self.lock:
                self.db.execute(
                    "INSERT INTO research_srs(memory_id,ease,interval_days,reps,lapses,due_at,"
                    "last_result,last_reviewed_at,last_score,last_similarity) VALUES(?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(memory_id) DO UPDATE SET ease=excluded.ease, interval_days=excluded.interval_days, "
                    "reps=excluded.reps, lapses=excluded.lapses, due_at=excluded.due_at, "
                    "last_result=excluded.last_result, last_reviewed_at=excluded.last_reviewed_at, "
                    "last_score=excluded.last_score, last_similarity=excluded.last_similarity",
                    (mid, ease, interval, reps, lapses, due, result, iso(at), 1.0 if correct else 0.0, float(similarity)),
                )
                self.db.execute(
                    "INSERT INTO research_quiz_log(day,memory_id,question,answer,grade,model_grade,similarity,created_at,dry) "
                    "VALUES(?,?,?,?,?,?,?,?,0)",
                    (day, mid, (question or "")[:400], (answer or "")[:800], result, (model_grade or "")[:40],
                     float(similarity), iso(at)),
                )
                self.db.commit()
            if correct:
                self.reinforce(mid, 0.3)
            else:
                # A miss still counts as a mention so the item stays in working memory, but interval resets.
                self.reinforce(mid, 0.05)
        else:
            with self.lock:
                self.db.execute(
                    "INSERT INTO research_quiz_log(day,memory_id,question,answer,grade,model_grade,similarity,created_at,dry) "
                    "VALUES(?,?,?,?,?,?,?,?,1)",
                    (day, mid, (question or "")[:400], (answer or "")[:800], result, (model_grade or "")[:40],
                     float(similarity), iso(at)),
                )
                self.db.commit()
        return {"id": mid, "grade": result, "interval_days": interval, "reps": reps, "lapses": lapses,
                "due_at": due, "ease": round(ease, 3), "similarity": round(float(similarity), 3), "dry": dry}

    def quiz_summary(self, day: str | None = None) -> dict[str, Any]:
        """Latest (or given day's) retrieval-practice results for a UI or digest."""
        with self.lock:
            if not day:
                r = self.db.execute("SELECT day FROM research_quiz_log WHERE dry=0 ORDER BY id DESC LIMIT 1").fetchone()
                day = r["day"] if r else now_dt().strftime("%Y-%m-%d")
            rows = self.db.execute(
                "SELECT grade, COUNT(*) n FROM research_quiz_log WHERE day=? AND dry=0 GROUP BY grade", (day,)
            ).fetchall()
            due_n = self.db.execute(
                "SELECT COUNT(*) n FROM memories m LEFT JOIN research_srs s ON s.memory_id=m.id "
                "WHERE m.kind='research_fact' AND m.archived=0 AND m.test=0 "
                "AND IFNULL(m.source_quote,'')!='' AND IFNULL(m.source_url,'')!='' "
                "AND (s.due_at IS NULL OR s.due_at<=?)",
                (iso(),),
            ).fetchone()["n"]
        counts = {r["grade"]: int(r["n"]) for r in rows}
        correct = counts.get("correct", 0)
        wrong = counts.get("wrong", 0)
        total = correct + wrong
        line = ""
        if total:
            line = f"Last quiz ({day}): {correct}/{total} correct, {wrong} missed."
        elif int(due_n or 0):
            line = f"{int(due_n)} source-linked facts are waiting for tonight's quiz."
        else:
            quoted = 0
            with self.lock:
                quoted = self.db.execute(
                    "SELECT COUNT(*) n FROM memories WHERE kind='research_fact' AND archived=0 AND test=0 AND source_quote!=''"
                ).fetchone()["n"]
            if quoted:
                line = "No quiz results yet."
            else:
                line = "Retrieval practice will start once new research notes include a source quote."
        return {"day": day, "correct": correct, "wrong": wrong, "total": total, "due": int(due_n or 0), "line": line}
