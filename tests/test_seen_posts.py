from datetime import datetime, timezone

from reddit_feedback import storage
from reddit_feedback.models import ItemType, RawItem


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


def _comment(id_, parent_id):
    return RawItem(
        id=id_,
        type=ItemType.COMMENT,
        subreddit="whoop",
        author="u1",
        text="text",
        score=1,
        created_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        permalink=f"https://reddit.com/r/whoop/comments/{parent_id}/{id_}",
        parent_id=parent_id,
        is_top_level=True,
    )


def test_load_seen_post_ids_empty_when_no_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert storage.load_seen_post_ids("whoop") == set()


def test_load_seen_post_ids_collects_across_runs_and_ignores_comments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started_at = datetime(2026, 8, 22, tzinfo=timezone.utc)

    run1 = storage.run_dir("whoop", started_at)
    storage.save_raw_items([_post("a"), _comment("c1", "a")], run1 / "raw_items.jsonl")

    run2 = storage.run_dir("whoop", datetime(2026, 8, 23, tzinfo=timezone.utc))
    storage.save_raw_items([_post("b")], run2 / "raw_items.jsonl")

    assert storage.load_seen_post_ids("whoop") == {"a", "b"}
    assert storage.load_seen_post_ids("other_subreddit") == set()
