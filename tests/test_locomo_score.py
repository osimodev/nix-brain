"""Retrieval formulas on fake integer ids. No LoCoMo text."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_recall_is_the_mean_fraction_not_all_or_nothing():
    from benchmarks.locomo.run_locomo import score_question

    scored = score_question([1, 2, 3], [1, 9, 8, 7, 6], k=5)
    assert scored["scored"] is True
    assert scored["hit"] == 1
    assert scored["recall"] == pytest.approx(1 / 3)
    # An all-or-nothing "every gold id is present" rate would be 0 here.
    assert scored["recall"] != 0
    assert scored["recall"] != 1

    complete = score_question([4, 5], [5, 4, 1, 2, 3], k=5)
    assert complete["hit"] == 1
    assert complete["recall"] == 1


def test_mrr_is_reciprocal_rank_or_zero():
    from benchmarks.locomo.run_locomo import score_question

    assert score_question([7], [1, 2, 7, 8, 9], k=5)["mrr"] == pytest.approx(1 / 3)
    missed = score_question([7], [1, 2, 3, 4, 5], k=5)
    assert missed["hit"] == 0
    assert missed["recall"] == 0
    assert missed["mrr"] == 0
    assert score_question([], [1, 2, 3], k=5) == {"scored": False}


def test_adversarial_empty_rate_is_not_the_hit_rate():
    from benchmarks.locomo.run_locomo import summarise

    rows = [
        {"scored": True, "category": 5, "n_retrieved": 0, "hit": 0, "recall": 0.0, "mrr": 0.0, "latency_ms": 1.0},
        {"scored": True, "category": 5, "n_retrieved": 2, "hit": 1, "recall": 1.0, "mrr": 1.0, "latency_ms": 2.0},
        {"scored": True, "category": 1, "n_retrieved": 0, "hit": 0, "recall": 0.0, "mrr": 0.0, "latency_ms": 3.0},
    ]
    summary = summarise(rows)
    assert summary["adversarial_empty_rate"] == 50.0
    assert "hit_at_5" in summary
    assert summary["hit_at_5"] != summary["adversarial_empty_rate"]


def test_headline_hit_excludes_category_5():
    from benchmarks.locomo.run_locomo import adversarial_summary, headline_summary

    rows = [
        {"scored": True, "category": 1, "n_retrieved": 1, "hit": 1, "recall": 1.0, "mrr": 1.0, "latency_ms": 1.0},
        {"scored": True, "category": 4, "n_retrieved": 1, "hit": 0, "recall": 0.0, "mrr": 0.0, "latency_ms": 1.0},
        {"scored": True, "category": 5, "n_retrieved": 3, "hit": 0, "recall": 0.0, "mrr": 0.0, "latency_ms": 1.0},
    ]
    headline = headline_summary(rows)
    adversarial = adversarial_summary(rows)
    assert headline["n_scored"] == 2
    assert headline["hit_at_5"] == 50.0
    assert adversarial["n_questions"] == 1
    assert adversarial["n_scored"] == 1
    assert adversarial["hit_at_5"] == 0.0


def test_published_december_table_is_unchanged():
    import hashlib
    published = ROOT / "benchmarks" / "locomo" / "published" / "public_port_bge_2026-12-06.json"
    digest = hashlib.sha256(published.read_bytes()).hexdigest()
    assert digest == "55d178cf14774962e3540717c98290090e8ee03ec7fb518f0b61b533bb7d3476"
    assert b"58.58" in published.read_bytes()


def test_readme_names_the_tiered_arm():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "plain vector" not in readme
    assert "tiered vector" in readme
    assert "58.58%" in readme
    assert "not a judged locomo score" in readme
    assert "adversarial questions are included" in readme
    page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8").lower()
    assert "plain vector" not in page
    assert "tiered vector" in page
