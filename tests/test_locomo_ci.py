"""CI runs the LoCoMo unit tests without the model extra or a download."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_workflow_installs_the_test_extra_and_lists_the_offline_files():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'pip install -e ".[test]"' in text
    assert ".[bge" not in text
    assert "download_model" not in text
    assert "locomo10.json" not in text
    for name in (
        "test_locomo_score.py",
        "test_pinned_inputs.py",
        "test_locomo_protocol.py",
        "test_locomo_arms.py",
        "test_locomo_answers.py",
        "test_locomo_clock.py",
        "test_locomo_method.py",
        "test_locomo_tuning.py",
        "test_locomo_publish.py",
    ):
        assert name in text
