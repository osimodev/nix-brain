"""Method card rendered from protocol.json so the numbers cannot drift."""
from __future__ import annotations

from benchmarks.locomo.protocol import load_protocol


def render_method_card(protocol: dict | None = None) -> str:
    protocol = protocol or load_protocol()
    defaults = protocol["code_defaults"]
    headline = protocol["headline"]
    seed_cap = int(defaults["seed_cap"])
    seed_min = defaults["seed_min"]
    idf = defaults["idf_cutoff"]
    link = defaults["related_min_weight"]
    k = int(headline["k"])
    budget = int(headline["budget_chars"])
    prefix = headline["query_prefix"]
    prefix_words = "empty" if prefix == "" else repr(prefix)
    lines = [
        "# LoCoMo method card",
        "",
        "This card is generated from `benchmarks/locomo/protocol.json`. "
        "It describes the headline run. It does not claim a leaderboard place.",
        "",
        "The scored ingestion is the public lossless turn index: session date, speaker, text, "
        "and the image caption when one is present. It is not observe, extract, or consolidate. "
        "There is no consolidate step and no extractor on the headline path.",
        "",
        "The evaluation clock is one hour after the last session.",
        "",
        f"Graph seeds at most {seed_cap} personal memories above seed_min {seed_min}.",
        f"Tokens with IDF under {idf} are not lexical seeds.",
        f"The bge query prefix is {prefix_words}.",
        "touch is false.",
        "Palace is off unless the arm name says palace.",
        "Category 5 is reported and is not inside the compared answer score.",
        "Retrieval Hit@5 from December 2026 is not this score.",
        "",
        f"`cosine_topk` is top-{k} cosine with no tier gate, no half-life, and no link expansion. "
        f"`vector` is the tiered arm. A related-link weight of 0.80 expands because the gate is {link}, "
        "the same cosine cutoff used when the link is stored.",
        "",
        f"Headline k is {k} and the character budget is {budget}. "
        f"The overflow rule is {headline['overflow']}.",
        f"Reader and judge temperature is {protocol['models']['temperature']}. "
        "Tests use a fake reader and do not call a model API.",
        "",
        "One command writes a new gitignored results file, not an edit of the 6 Dec JSON: "
        "`python benchmarks/locomo/run_locomo.py`. "
        "`python benchmarks/locomo/publish.py check FILE` allows that file only when it has "
        "soft, strict, F1, category 5, cosine_topk, the headline ranker, the config hash, "
        "input hashes, and the code SHA, and it refuses question, answer, evidence, dialogue, and gold fields.",
        "",
    ]
    return "\n".join(lines)
