# LoCoMo retrieval results

Retrieval only (no LLM answering): does the right dialogue turn appear in the top 5 recalled memories? Method: see the docstring of `run_locomo.py`.

## Public port, reproduced 2026-12-06 (UTC)

Run with `python benchmarks/locomo/run_locomo.py` on a CPU-only Linux box, embedder = bge-small-en-v1.5 (ONNX), 10 conversations, 5882 turns. Raw aggregates: [`published/public_port_bge_2026-12-06.json`](published/public_port_bge_2026-12-06.json).

| Mode | Any-Evidence Hit@5 (%) | Full-Evidence Recall@5 (%) | MRR@5 | Adversarial empty-rate (%) | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| vector | 49.34 | 44.22 | 0.3471 | 2.24 | 14.01 | 17.17 |
| graph | 57.77 | 52.23 | 0.3979 | 0.22 | 15.4 | 18.47 |
| graph + palace | 58.58 | 52.95 | 0.4086 | 0.22 | 15.37 | 18.37 |

By LoCoMo category (Any-Evidence Hit@5, %):

| Category | vector | graph | graph + palace |
|---|---:|---:|---:|
| Multi-hop | 50.71 | 54.96 | 56.38 |
| Temporal | 61.99 | 64.17 | 65.11 |
| Open-domain | 32.61 | 36.96 | 36.96 |
| Single-hop | 54.70 | 61.24 | 61.83 |
| Adversarial | 32.74 | 52.69 | 53.59 |

Latency is wall-clock `recall()` time per question on that box (shared, CPU only), including the query embedding.

## Internal baseline from the private build (27 Nov 2026)

The first frozen baseline was run on the author's private build of the same engine (same 10 conversations, 5,882 turns, 1,986 QA pairs, 1,982 scored), on a Mac Studio.
It is recorded in the author's private scoreboard, which is not part of this repo.

| Mode | Any-Evidence Hit@5 (%) | Full-Evidence Recall@5 (%) | MRR@5 | Adversarial empty-rate (%) |
|---|---:|---:|---:|---:|
| vector | 49.34 | 44.22 | 0.3471 | 2.24 |
| graph | 57.77 | 52.23 | 0.3979 | 0.22 |
| graph + palace | 58.98 | 53.39 | 0.4092 | 0.22 |

## Reading the two together

* `vector` and `graph` reproduce the private baseline to the last digit on all four metrics.
* `graph + palace` is slightly lower in the public port (58.58 vs 58.98 Hit@5). The palace classifier here is a clean, generic rewrite (the private one was tuned on the author's own memories), so the 2-of-3 palace links differ a little. That is the likely cause; it was not isolated.
* The palace is close to a wash on LoCoMo: the questions are factual and never type an emoji code.
* These are retrieval numbers, not end-to-end answer accuracy, and they are not comparable with published LoCoMo answer-quality scores (J-score / F1 from other memory systems).

## Not in this repo

A cross-encoder rerank prototype reached 70.25% Hit@5 on the answerable questions of the same 10 conversations in a private run on 27 Nov 2026, against 60.29% for graph + palace in that same run (answerable-question subset, so slightly different from the all-questions table above). It is not shipped in this preview; see the roadmap.
