from datetime import datetime, timezone

from reddit_feedback import storage
from reddit_feedback.models import Classification, ItemType, RawItem


def _post(id_):
    return RawItem(
        id=id_,
        type=ItemType.POST,
        subreddit="whoop",
        author="u1",
        text="text",
        score=1,
        created_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        permalink=f"https://reddit.com/r/whoop/comments/{id_}",
        parent_id=None,
        is_top_level=True,
    )


def _classification(item_id):
    return Classification(
        item_id=item_id,
        is_relevant=True,
        themes=["theme"],
        sentiment=0.0,
        intensity=0.0,
        confidence=1.0,
        rationale="",
    )


def test_merge_runs_dedupes_overlapping_items(tmp_path):
    run1 = tmp_path / "run1"
    run1.mkdir()
    storage.save_raw_items([_post("a"), _post("b")], run1 / "raw_items.jsonl")
    storage.save_classifications([_classification("a"), _classification("b")], run1 / "classifications.jsonl")

    run2 = tmp_path / "run2"
    run2.mkdir()
    storage.save_raw_items([_post("b"), _post("c")], run2 / "raw_items.jsonl")
    storage.save_classifications([_classification("b"), _classification("c")], run2 / "classifications.jsonl")

    items, classifications = storage.merge_runs([run1, run2])
    assert {i.id for i in items} == {"a", "b", "c"}
    assert {c.item_id for c in classifications} == {"a", "b", "c"}


def test_merge_runs_tolerates_missing_classifications_file(tmp_path):
    run1 = tmp_path / "run1"
    run1.mkdir()
    storage.save_raw_items([_post("a")], run1 / "raw_items.jsonl")
    # no classifications.jsonl written

    items, classifications = storage.merge_runs([run1])
    assert len(items) == 1
    assert classifications == []
