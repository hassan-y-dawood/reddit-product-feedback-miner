import pytest

from reddit_feedback.classifier import (
    _extract_json_array,
    _format_batch,
    classify_batch,
    discover_taxonomy,
    run_classification,
)
from reddit_feedback.models import ItemType, RawItem, Theme
from datetime import datetime, timezone


def test_extract_json_array_plain():
    raw = '[{"item_id": "a", "is_relevant": true}]'
    assert _extract_json_array(raw) == [{"item_id": "a", "is_relevant": True}]


def test_extract_json_array_with_surrounding_prose():
    raw = 'Here is the result:\n[{"item_id": "a"}]\nHope that helps!'
    assert _extract_json_array(raw) == [{"item_id": "a"}]


def test_extract_json_array_raises_when_missing():
    with pytest.raises(ValueError):
        _extract_json_array("no json here")


def test_format_batch_truncates_long_text():
    item = RawItem(
        id="a",
        type=ItemType.COMMENT,
        subreddit="whoop",
        author="u1",
        text="x" * 2000,
        score=1,
        created_utc=datetime.now(timezone.utc),
        permalink="https://reddit.com/x",
        parent_id=None,
        is_top_level=True,
    )
    formatted = _format_batch([item])
    assert "item_id: a" in formatted
    assert len(formatted) < 2000


def _items(n: int) -> list[RawItem]:
    return [
        RawItem(
            id=f"item{i}",
            type=ItemType.COMMENT,
            subreddit="whoop",
            author=f"u{i}",
            text=f"Comment number {i} about the product.",
            score=1,
            created_utc=datetime.now(timezone.utc),
            permalink=f"https://reddit.com/{i}",
            parent_id=None,
            is_top_level=True,
        )
        for i in range(n)
    ]


def test_discover_taxonomy_parses_and_appends_other(monkeypatch):
    monkeypatch.setattr(
        "reddit_feedback.classifier._call_claude_cli",
        lambda prompt, model, system_prompt=None: (
            '[{"name": "battery life", "description": "Battery drain complaints."},'
            ' {"name": "sync reliability", "description": "App sync issues."}]'
        ),
    )
    themes = discover_taxonomy(_items(5), sample_size=150)
    names = [t.name for t in themes]
    assert names == ["battery life", "sync reliability", "Other"]
    assert all(isinstance(t, Theme) for t in themes)


def test_discover_taxonomy_dedupes_across_batches(monkeypatch):
    calls = {"n": 0}

    def fake_call(prompt, model, system_prompt=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return '[{"name": "battery life", "description": "First description."}]'
        return '[{"name": "battery life", "description": "Duplicate, should be ignored."}, {"name": "pricing", "description": "Cost complaints."}]'

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    themes = discover_taxonomy(_items(25), sample_size=150, batch_size=20)
    names = [t.name for t in themes]
    assert names == ["battery life", "pricing", "Other"]
    battery = next(t for t in themes if t.name == "battery life")
    assert battery.description == "First description."


def test_discover_taxonomy_samples_when_more_items_than_sample_size(monkeypatch):
    seen_prompts = []

    def fake_call(prompt, model, system_prompt=None):
        seen_prompts.append(prompt)
        return "[]"

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    discover_taxonomy(_items(200), sample_size=50, batch_size=50)
    total_items_seen = sum(p.count("item_id:") for p in seen_prompts)
    assert total_items_seen == 50


def test_discover_taxonomy_empty_items_returns_empty_list():
    assert discover_taxonomy([], sample_size=150) == []


def test_discover_taxonomy_skips_failed_batch(monkeypatch, caplog):
    def fake_call(prompt, model, system_prompt=None):
        raise RuntimeError("claude CLI exited 1")

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    themes = discover_taxonomy(_items(5), sample_size=150)
    assert themes == []


def test_classify_batch_requires_exactly_one_of_topic_or_taxonomy():
    with pytest.raises(ValueError):
        classify_batch(_items(1), topic=None, taxonomy=None)
    with pytest.raises(ValueError):
        classify_batch(_items(1), topic="sleep", taxonomy=[Theme(name="Other", description="")])


def test_classify_batch_discovery_mode_uses_taxonomy_prompt(monkeypatch):
    captured = {}

    def fake_call(prompt, model, system_prompt=None):
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        return '[{"item_id": "item0", "is_relevant": true, "themes": ["battery life"], "sentiment": -0.5, "intensity": 0.4, "confidence": 0.8, "paraphrase": "Battery drains fast."}]'

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    taxonomy = [Theme(name="battery life", description="Battery drain complaints."), Theme(name="Other", description="Catch-all.")]
    results = classify_batch(_items(1), taxonomy=taxonomy)

    assert results[0].themes == ["battery life"]
    assert "battery life: Battery drain complaints." in captured["prompt"]
    assert captured["system_prompt"] != None
    assert "taxonomy" in captured["system_prompt"].lower()


def test_run_classification_discovery_mode_passes_taxonomy_through(monkeypatch):
    monkeypatch.setattr(
        "reddit_feedback.classifier._call_claude_cli",
        lambda prompt, model, system_prompt=None: "[]",
    )
    taxonomy = [Theme(name="Other", description="Catch-all.")]
    results = run_classification(_items(1), taxonomy=taxonomy)
    assert results == []
