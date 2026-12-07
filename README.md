# nix-brain: graph memory for local LLMs (early preview)

> **Early preview.** An independent open-source project, built with Grok. Not an official xAI or Grok product.
> Website: <https://osimodev.github.io/nix-brain/> · Hub: <https://osimodev.github.io/> · No PyPI package yet, so install from GitHub (below).

**N.I.X. = Neural Index eXperience.** nix-brain (package `nix_brain`, class `NixMemory`) is graph memory for local LLMs and long-term memory for AI agents: the memory system behind a private, local AI assistant.
It stores what a person tells their assistant as small memories in SQLite, wires them into a graph, and recalls the few that matter for the next message.
No cloud, no tokens, no services: SQLite + a small embedding model + numpy.

```
$ python examples/quickstart.py
stored 39 memories (embedder: Embedder)

Q: Which cat is scared of the vacuum?
   #2   [meaning 0.81] Miso, the grey cat, is afraid of the vacuum cleaner.
   #1   [meaning 0.58] The user has two cats called Miso and Pickle.
   #3   [topic cat] Pickle the cat was adopted from a rescue shelter in March.

Q: When should the budgeting app beta launch?
   #12  [meaning 0.83] The user wants to launch the budgeting app beta in June.
   #28  [meaning 0.61] The user is saving for a new laptop and plans to buy one after the app beta ships.
   #10  [meaning 0.70] The user is building a budgeting app in their spare time.
```

(The demo data is entirely invented. The bracket shows *why* each memory fired: by meaning, by a topic neuron, by rare shared words.)

A short recorded run of this example, plus the LoCoMo table, is on the [website](https://osimodev.github.io/nix-brain/#demo).

## How it works

* **Memories are neurons.** Each memory has text, topics, an emotion, a "why it matters", a strength and an embedding. Each topic tag is a concept neuron.
* **Synapses.** Links between related memories, memory-to-topic edges, chains of facts taught in a row, and learned (Hebbian) edges between memories that fired together.
* **Recall is a thought.** The message seeds neurons by meaning, by rare shared words, by topic names and by typed emoji codes; activation spreads two hops with decay;
  lateral inhibition removes near-duplicates; the top few fit inside a character budget. Pure Python, about 15 ms per question on a CPU-only box (see the benchmark notes).
* **Hierarchical and adaptive.** Strength grows when a topic comes up again, and fades with a half-life (chat 7 days, taught 60). Old memories need a stronger trigger to surface.
* **Sleep.** `consolidate()` decays unused memories, fades and prunes unused synapses, merges near-duplicates, compresses stale memories to a keyword gist (the original is archived, never deleted),
  queues LLM summaries of faded clusters and promotes recurring behaviour patterns to core rules (versioned).
* **Emoji palace (optional).** Every personal memory can carry a 3-emoji address (Subject + Emotion + Role). Memories sharing two slots get a weak link.
* **Model-agnostic.** The few steps that need an LLM (extract memories from a chat, label a taught fact, summarise) take a `generate(system, user, max_tokens)` callable. Recall never calls an LLM.

Details: [docs/DESIGN.md](docs/DESIGN.md).

## Install

```bash
git clone https://github.com/osimodev/nix-brain && cd nix-brain
pip install -e ".[bge,test]"            # numpy + onnxruntime + tokenizers (+ pytest)
python scripts/download_model.py        # BAAI/bge-small-en-v1.5 (MIT), ~130 MB, into ./models/bge-small-en-v1.5
```

That checkout copy is used when the memory root does not already have a model, so `python examples/quickstart.py` and `NixMemory(Path("./my-agent"))` both see it.
Without the model, nix-brain falls back to a dependency-free **hash embedder** that matches on shared words, not meaning. That is for tests and demos only
(`{"embedder": "hash"}`); real recall needs the bge model.

| config / env | meaning | default |
|---|---|---|
| `cfg["embedder"]` | `bge`, `hash` or `auto` | `auto` (bge if the model is present, else hash with a warning) |
| `cfg["embed_model_dir"]` / `NIX_BRAIN_MODEL_DIR` | folder with `model.onnx` + `tokenizer.json` | `<root>/models/bge-small-en-v1.5`, else the checkout's `models/bge-small-en-v1.5` |
| `cfg["memory_mode"]` | `graph`, `vector` or `shadow` | `graph` |
| `cfg["memory_max_recall"]` | memories per recall | 7 (benchmark uses 5) |
| `cfg["memory_recall_chars"]` | character budget of the recalled block | 5500 |
| `NIX_BRAIN_TZ` | display timezone (IANA name) | `UTC` |

## Quickstart

```python
from pathlib import Path
from nix_brain import NixMemory

mem = NixMemory(Path("./my-agent"))                    # data lives in ./my-agent/memory/nix_brain.db
mem.add("The user has two cats called Miso and Pickle.", source="chat", topics=["cats", "pets"], emotion="affection")
mem.teach("The user is allergic to peanuts.")          # high strength, chained to the previous taught fact
r = mem.recall("what are my cats called?")
print(r["block"])                                      # paste into your prompt
mem.consolidate()                                      # run nightly
```

Run the bundled synthetic example: `python examples/quickstart.py` (add `--hash` to skip the model).
To let a local model write memories from chats, pass your own generate function:

```python
def generate(system: str, user: str, max_tokens: int) -> str | None:
    ...  # call your local LLM here and return its text, or None if it is busy

mem.observe(user_text, assistant_reply)                # cheap bookkeeping now
mem.run_pending(generate, max_jobs=1)                  # LLM extraction later, when idle
```

## LoCoMo benchmark notes

Retrieval only, on the official [LoCoMo](https://github.com/snap-research/locomo) conversations (10 conversations, 5,882 turns): does the gold evidence turn appear in the top 5 recalled memories?
Reproduced with this repo's code (bge-small, CPU only, 6 Dec 2026):

| Mode | Any-Evidence Hit@5 | Full-Evidence Recall@5 | MRR@5 |
|---|---:|---:|---:|
| vector | 49.34% | 44.22% | 0.3471 |
| graph | 57.77% | 52.23% | 0.3979 |
| graph + palace | 58.58% | 52.95% | 0.4086 |

* The neuron graph row is +8.4 points of Any-Evidence Hit@5 and +8.0 points of Full-Evidence Recall@5 above the tiered vector row (57.77% versus 49.34% Hit@5). In this table, `vector` is that tiered vector arm. The per-category table, latency and caveats are in [RESULTS.md](benchmarks/locomo/RESULTS.md).
* The graph + palace row is a separate comparison, at 58.58% retrieval Any-Evidence Hit@5. That figure is not a judged LoCoMo score. Adversarial questions are included in this published table.
* Adversarial questions have no true answer in LoCoMo, so returning nothing for them is the right behaviour. The graph almost never returns nothing (0.22% empty vs 2.24% for vector), which is **not** a win: there is no abstention gate yet (on the roadmap).
* `vector` and `graph` match the author's private baseline run of 27 Nov 2026 exactly; `graph + palace` is 0.4 points lower here, probably because the palace classifier in this repo is a generic rewrite.
* These are **retrieval** numbers, not end-to-end answer accuracy, so they cannot be compared with LLM-judged LoCoMo scores from other systems.
* LoCoMo is CC BY-NC 4.0 and is not redistributed: the script downloads the pinned file. Reproduce with `python benchmarks/locomo/run_locomo.py` (about 3 minutes on 8 CPUs; `--limit 1` for a quick check).
* Headline knobs (k, character budget, tier thresholds, seed floor, half-lives, empty bge query prefix, touch off) are frozen in [protocol.json](benchmarks/locomo/protocol.json). The runner copies that file's hash into the results JSON. Every arm uses the same k and the same skip-and-continue character budget.

## Tests

`python -m pytest -q` runs offline in under a second with the hash embedder. GitHub Actions runs it on Python 3.10 and 3.12. The tests cover recall, vector mode, reinforcement, teach chains,
Hebbian bookkeeping, consolidation and export, LLM extraction with a fake generate function, the save filters, the palace codes and the synthetic example.

## Roadmap

* A cross-encoder rerank stage and BM25 + dense hybrid fusion (private prototypes: the rerank prototype reached 70.25% Hit@5 on LoCoMo answerable questions, see RESULTS.md).
* A small in-memory index of people, dates and places for fast factual lookups.
* A proper end-to-end LoCoMo / LongMemEval harness with answer scoring, so the numbers can be compared with other memory systems.
* An adapter for popular local-LLM chat servers, and a PyPI release.
* An abstention gate (return nothing when nothing is relevant) and a better palace classifier.

## Privacy

The database holds whatever you teach it, in plain SQLite under `<root>/memory/`. That folder, `logs/`, `models/` and `*.db` are git-ignored. This repo ships no personal data;
the example data is invented. There is no telemetry and nothing leaves your machine except the optional one-off model and dataset downloads.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licence ([LICENSE](LICENSE)).

---

If you install it and enjoy it, don't buy us a coffee, just watch one of our YouTube videos in full at https://www.youtube.com/@jnjaistudio
