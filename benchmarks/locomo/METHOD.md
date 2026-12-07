# LoCoMo method card

This card is generated from `benchmarks/locomo/protocol.json`. It describes the headline run. It does not claim a leaderboard place.

The scored ingestion is the public lossless turn index: session date, speaker, text, and the image caption when one is present. It is not observe, extract, or consolidate. There is no consolidate step and no extractor on the headline path.

The evaluation clock is one hour after the last session.

Graph seeds at most 24 personal memories above seed_min 0.58.
Tokens with IDF under 2.0 are not lexical seeds.
The bge query prefix is empty.
touch is false.
Palace is off unless the arm name says palace.
Category 5 is reported and is not inside the compared answer score.
Retrieval Hit@5 from December 2026 is not this score.

`cosine_topk` is top-5 cosine with no tier gate, no half-life, and no link expansion. `vector` is the tiered arm. A related-link weight of 0.80 expands because the gate is 0.72, the same cosine cutoff used when the link is stored.

Headline k is 5 and the character budget is 5500. The overflow rule is skip-and-continue.
Reader and judge temperature is 0. Tests use a fake reader and do not call a model API.

One command writes a new gitignored results file, not an edit of the 6 Dec JSON: `python benchmarks/locomo/run_locomo.py`. `python benchmarks/locomo/publish.py check FILE` allows that file only when it has soft, strict, F1, category 5, cosine_topk, the headline ranker, the config hash, input hashes, and the code SHA, and it refuses question, answer, evidence, dialogue, and gold fields.
