from datetime import datetime, timezone

from reddit_feedback import storage
from reddit_feedback.models import Classification, ItemType, RawItem


def _sample_item() -> RawItem:
    return RawItem(
        id="abc123",
        type=ItemType.COMMENT,
        subreddit="ouraring",
        author="throwaway",
        text="Sync has been dropping constantly since the last app update.",
        score=42,
        created_utc=datetime(2026, 1, 15, tzinfo=timezone.utc),
        permalink="https://reddit.com/r/ouraring/comments/abc123",
        parent_id="xyz789",
        is_top_level=False,
    )


def test_raw_item_roundtrip(tmp_path):
    items = [_sample_item()]
    path = tmp_path / "raw_items.jsonl"
    storage.save_raw_items(items, path)
    loaded = storage.load_raw_items(path)
    assert loaded == items


def test_classification_roundtrip(tmp_path):
    classifications = [
        Classification(
            item_id="abc123",
            is_relevant=True,
            themes=["sync reliability"],
            sentiment=-0.7,
            intensity=0.6,
            confidence=0.9,
            rationale="User reports repeated sync failures post-update.",
        )
    ]
    path = tmp_path / "classifications.jsonl"
    storage.save_classifications(classifications, path)
    loaded = storage.load_classifications(path)
    assert loaded == classifications


def test_run_dir_creates_nested_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started_at = datetime(2026, 8, 8, 12, 0, 0, tzinfo=timezone.utc)
    path = storage.run_dir("ouraring", started_at)
    assert path.exists()
    assert path.name == "20260808T120000Z"
    assert path.parent.name == "ouraring"


def test_taxonomy_roundtrip(tmp_path):
    from reddit_feedback.models import Theme

    taxonomy = [
        Theme(name="battery life", description="Complaints or praise about battery drain or charging."),
        Theme(name="Other", description="Doesn't fit any other discovered theme."),
    ]
    path = tmp_path / "taxonomy.json"
    storage.save_taxonomy(taxonomy, path)
    loaded = storage.load_taxonomy(path)
    assert loaded == taxonomy
