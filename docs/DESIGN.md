# N.I.X. design notes

N.I.X. (Neural Index eXperience, package `nix_brain`, class `NixMemory`) is a small long-term memory for a local chat model.
It is model-agnostic: storage and retrieval are plain SQLite plus a local embedding model. The few steps that need an LLM
(extracting memories from a chat, labelling a taught fact, summarising faded memories) take a
`generate(system, user, max_tokens) -> str | None` callable that you provide.

Local, open source and token-free. SQLite FTS5 for text, `BAAI/bge-small-en-v1.5` (MIT, ONNX, onnxruntime) for meaning. No network access.

## Goals

1. **Active.** Every memory can be searched by words (FTS5), by meaning (embeddings), by topic, by emotion and by time.
2. **Hierarchical.** Recent memories are easy to recall; older ones surface only when something clearly triggers them.
3. **Emotional.** Each memory stores an emotion, a valence, an intensity and *why it matters*.
4. **Adaptive.** When a topic comes up again, its memories and topic path get stronger. Memories recalled together get linked (Hebbian).
   Facts taught in a row form a chain.
5. **Core personality.** A compact set of identity, relationship, style and values rules that is always loaded and changes slowly (every change is versioned).
6. **Time-aware.** Recalled memories carry an absolute date and a relative age.

## Data model (`<root>/memory/nix_brain.db`)

| table | purpose |
|---|---|
| `memories` | text, why, topics, emotion/valence/intensity, source (`taught`/`chat`/`import`/`summary`/`seed`/`pattern`/`web`), kind (`fact`/`core`/`core_candidate`/`research_fact`), strength, pinned, archived, embedding, emoji palace code, compression state |
| `memories_fts` | FTS5 index over text/why/topics/emotion (kept in sync by triggers) |
| `links` | from, to, type (`chain`, `related`, `same_topic`, `evidence`, `summary_of`), weight |
| `topics` | topic path weights (grow on repeats) |
| `pending` | durable work queue (extract, enrich, summarise, reinforce, recalled, hebbian) |
| `neuron_synapses` | learned (Hebbian) edges between memories |
| `core_versions` | a snapshot of the personality block each time it changes (restorable) |
| `memory_archive` | full text of memories that were compressed to a keyword gist (never deleted) |
| `research_srs`, `research_quiz_log` | spaced-repetition schedule for source-linked research facts |

## Scoring (vector mode)

* `activation = (1 - e^(-strength/2)) * 0.5^(age/half_life)`; age counts from `last_seen`. Half-lives: chat 7 days, taught 60, summary 90, web 30. Pinned memories don't decay.
* Tiers: **core** (pinned or personality), **recent** (seen in the last 3 days), **working** (activation >= 0.2), **long-term** (the rest).
* Recall threshold on cosine similarity by tier: recent 0.60, working 0.65, long-term 0.70. Cue words ("remember", "last time") lower each by 0.05.
  Topic and keyword overlap add a small bonus.
* At most 5 primary memories plus up to 2 linked ones, capped by a character budget.

## The neuron graph (graph mode, default)

`nix_brain/brain.py` treats each memory as a neuron and each topic tag as a concept neuron.

* **Synapses:** existing `links`, memory-to-concept edges, learned Hebbian edges, and optional 2-of-3 shared-slot "palace" edges.
* **Seeding:** by meaning (embedding similarity), by rare shared words (IDF-weighted), by concept names in the query, and by 3-emoji codes typed in the query.
* **Spreading:** two hops of truncated personalised PageRank with decay and fan-out normalisation.
* **Lateral inhibition:** an activation floor, near-duplicate suppression (cosine > 0.92), a cap on research facts, then top-k inside the character budget.
* **Learning:** neurons that fire together in a prompt strengthen their synapse (`w += eta * (1 - w)`). A nightly `sleep()` fades unused learned synapses,
  prunes weak ones and merges near-duplicate neurons (the newer one is archived, not deleted).

It is pure Python + numpy + SQLite: no services and no LLM calls on the recall path.

## The emoji palace

Every personal memory can carry a 3-emoji address: **Subject + Emotion + Memory role**, each from a small closed palette
(`nix_brain/palace.py`). Memories that share two of the three slots get a weak graph link. A model can write the code during extraction;
if it doesn't, a deterministic keyword classifier fills it in. The palace is optional: on LoCoMo (below) its effect is small.

## Write path

* `observe(user, assistant)` records the exchange cheaply and queues `reinforce` (an embedding match >= 0.78 strengthens an existing memory) and `extract` (LLM).
* `extract`: the LLM proposes 0-2 memories as JSON. A strict filter (`hygiene.py`) drops chatter, questions, moods of the moment and anything that came from the assistant's own words.
  A candidate with >= 0.87 similarity to an existing memory merges into it; otherwise it is inserted and linked to related memories.
* `teach(fact)` inserts at high strength and chains to the previous taught fact when they are related.
* Background work runs through `run_pending(generate)`. Call it when your app is idle.

## Consolidation (`consolidate()`, run it nightly)

* Chat memories not seen for more than 7 days decay by 2% a day (floor 0.2); taught ones by 0.5% a day (floor 1.0).
* Tiers are recomputed. Faded clusters (3+ memories on one topic, old, low activation) are queued for an LLM summary; the originals are archived but stay searchable.
* A `core_candidate` seen on 3+ different days is promoted to core, and the change is versioned.
* Memories not recalled for 10 days are compressed to a keyword gist; the full original is kept in `memory_archive` and restored when the memory fires again.
* Exports: `memory/taught.md` and `memory/memory_map.md`.

## Public API

```python
from pathlib import Path
from nix_brain import NixMemory

mem = NixMemory(Path("./my-agent"), {"embedder": "bge"})   # data in ./my-agent/memory/nix_brain.db
mem.add(text, source="chat", why="", topics=["x"], emotion="joy")
mem.teach(text, why="", core=False)
mem.recall(message, exclude_ids=core_ids)   # {"block", "items", "ms", ...}
mem.core_profile(); mem.core_block()
mem.search(q, topic=..., emotion=..., date_from=..., date_to=...)
mem.strengthen(id); mem.observe(user, reply); mem.run_pending(generate)
mem.consolidate(); mem.export_all()
```

Time handling is wall-clock based. For historical data pass `created_at=` to `add()` (the LoCoMo runner does this).
The display timezone defaults to UTC; set `NIX_BRAIN_TZ=Europe/London` (any IANA name) to change it.

## Not in this preview

Cross-encoder reranking, BM25/dense hybrid fusion, pseudo-relevance feedback and a micro-index of people/dates/places exist as private prototypes
and are deliberately left out of this first release. See the roadmap in the README.
