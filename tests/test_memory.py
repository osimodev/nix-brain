import json
from pathlib import Path

from nix_brain import NixMemory
from nix_brain.hygiene import is_chatter, junk_reason, keyword_gist
from nix_brain.palace import classify_personal_memory, validate_code, display_code, describe_code


def test_recall_finds_relevant_memory(mem):
    r = mem.recall("what is the name of my grey cat that hates the vacuum?", touch=False)
    assert r["items"], "expected at least one recalled memory"
    assert "Miso" in r["items"][0]["text"]
    assert r["block"].startswith("(Your memory")


def test_recall_is_quiet_when_nothing_matches(mem):
    r = mem.recall("quantum chromodynamics lattice gauge", touch=False)
    assert r["items"] == []
    assert r["block"] == ""


def test_vector_mode_matches_exact_text(mem):
    r = mem.recall("The user prefers oolong tea over coffee.", mode="vector", touch=False)
    assert r["mode"] == "vector"
    assert r["items"] and "oolong" in r["items"][0]["text"]


def test_reinforce_raises_strength(mem):
    before = mem.get(1)["strength"]
    mem.strengthen(1, 0.5)
    assert mem.get(1)["strength"] > before


def test_teach_chains_facts(tmp_path):
    m = NixMemory(tmp_path, {"embedder": "hash"})
    a = m.teach("The user's sister lives in Lisbon.")
    b = m.teach("The user's sister works as a nurse.")
    assert b["chained_to"] == a["id"]


def test_touching_recall_queues_bookkeeping_and_hebbian_links(mem):
    mem.recall("tell me about my cats and the grey cat", touch=True)
    assert mem.pending_count() > 0
    mem.process_cheap()
    assert mem.pending_count() == 0


def test_consolidate_and_export(mem, tmp_path):
    res = mem.consolidate()
    assert "decayed" in res and "tiers" in res
    assert (tmp_path / "memory" / "memory_map.md").is_file()


def test_run_pending_extracts_memories_with_a_fake_llm(tmp_path):
    m = NixMemory(tmp_path, {"embedder": "hash"})

    def fake_generate(system, user, max_tokens):
        return json.dumps({"memories": [{
            "fact": "The user is planning a trip to Portugal in the spring.",
            "topics": ["travel"], "emotion": "excitement", "valence": 0.6, "intensity": 0.5,
            "why": "An upcoming plan.", "same_as": None}]})

    m.observe("I'm planning a trip to Portugal in the spring, really looking forward to it", "That sounds lovely.")
    for _ in range(4):
        m.run_pending(fake_generate, max_jobs=3)
    texts = [x["text"] for x in m.search("Portugal")]
    assert any("Portugal" in t for t in texts)


def test_chatter_and_junk_filters():
    assert is_chatter("haha ok thanks")
    assert not is_chatter("I'm moving to Lisbon next month for a new job")
    assert junk_reason("The user said hello") == "too short"
    assert junk_reason("The user asked about what the weather would be like tomorrow") == "question only"
    assert junk_reason("The user is moving to Lisbon next month for a new job") == ""


def test_keyword_gist_keeps_whole_words_in_order():
    text = "The user is training for a half marathon in April and runs along the canal three mornings every week."
    gist = keyword_gist(text, {}, ratio=0.4)
    assert "marathon" in gist and len(gist) < len(text)


def test_palace_codes_are_valid():
    code = classify_personal_memory("The user's sister lives in Lisbon.", ["family"], "affection")
    assert validate_code(code) == code
    assert describe_code(code).startswith("family")
    assert display_code(code)
    assert validate_code("not an emoji code") == ""


def test_model_dir_falls_back_to_the_checkout_download(tmp_path, monkeypatch):
    """download_model.py writes ./models next to the checkout, while NixMemory's root is often elsewhere."""
    import nix_brain.embedder as embedder

    monkeypatch.delenv("NIX_BRAIN_MODEL_DIR", raising=False)
    checkout_model = Path(embedder.__file__).resolve().parents[1] / "models" / "bge-small-en-v1.5"
    created = []
    already = (checkout_model / "model.onnx").is_file() and (checkout_model / "tokenizer.json").is_file()
    if not already:
        checkout_model.mkdir(parents=True, exist_ok=True)
        for name, body in (("model.onnx", b"x"), ("tokenizer.json", b"{}")):
            path = checkout_model / name
            path.write_bytes(body)
            created.append(path)
    try:
        memory_root = tmp_path / "agent-data"
        assert embedder.model_dir_for(memory_root, {}) == checkout_model

        local = memory_root / "models" / "bge-small-en-v1.5"
        local.mkdir(parents=True)
        (local / "model.onnx").write_bytes(b"x")
        (local / "tokenizer.json").write_bytes(b"{}")
        assert embedder.model_dir_for(memory_root, {}) == local

        monkeypatch.setenv("NIX_BRAIN_MODEL_DIR", str(tmp_path / "from-env"))
        assert embedder.model_dir_for(memory_root, {}) == tmp_path / "from-env"
        assert embedder.model_dir_for(memory_root, {"embed_model_dir": str(tmp_path / "from-cfg")}) == tmp_path / "from-cfg"
    finally:
        for path in created:
            path.unlink(missing_ok=True)
        if created:
            for directory in (checkout_model, checkout_model.parent):
                try:
                    directory.rmdir()
                except OSError:
                    break


def test_set_emoji_returns_false_when_the_memory_is_missing(tmp_path):
    m = NixMemory(tmp_path, {"embedder": "hash"})
    code = classify_personal_memory("The user's sister lives in Lisbon.", ["family"], "affection")
    assert m.set_emoji(404, code) is False
    mid = m.add("The user's sister lives in Lisbon.", topics=["family"], emotion="affection")
    assert m.set_emoji(mid, "nope") is False
    assert m.set_emoji(mid, code) is True
    assert m.get(mid)["emoji"] == code


def test_prompt_examples_are_valid_palace_codes():
    import re

    from nix_brain.palace import prompt_legend, prompt_summary

    for text in (prompt_legend(), prompt_summary()):
        found = re.search(r"(?:example:|e\.g\.)\s*(\S+)", text)
        assert found, text
        example = found.group(1).strip(".,)")
        assert validate_code(example), repr(example)
        assert describe_code(example).startswith("family")
