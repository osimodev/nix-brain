# LoCoMo tuning disclosure

`locomo10.json` has no held-out split. The same 10 conversations are the only evaluation file.

The headline config was frozen in `benchmarks/locomo/protocol.json` before a judged run. Every knob in that file is frozen: headline `k`, `budget_chars`, `touch`, `query_prefix`, `palace`, `overflow`, and the code defaults `memory_max_recall`, `memory_recall_chars`, `seed_min`, `research_min`, `seed_cap`, `hops`, `decay`, `idf_cutoff`, `link_similarity`, `related_min_weight`, tier thresholds, half-lives, `recent_days`, `intra_op_num_threads`, and the reader and judge model ids at temperature 0.

No sweep on these 10 conversations was used for the headline. The headline entry point refuses `--sweep`.

Exploratory flags write a different filename and cannot be copied into the headline artifact.

The private rerank prototype is out of scope. It is not in this run.

A headline artifact names this file and the SHA-256 of `protocol.json`.
