from datetime import datetime, timedelta, timezone

from reddit_feedback.models import Classification, ItemType, RawItem
from reddit_feedback.scoring import aggregate_themes

NOW = datetime.now(timezone.utc)


def _item(id_, author, score, days_ago, text="feedback text"):
    return RawItem(
        id=id_,
        type=ItemType.COMMENT,
        subreddit="whoop",
        author=author,
        text=text,
        score=score,
        created_utc=NOW - timedelta(days=days_ago),
        permalink=f"https://reddit.com/r/whoop/comments/{id_}",
        parent_id=None,
        is_top_level=True,
    )


def _classification(item_id, themes, sentiment=-0.5, intensity=0.5, is_relevant=True, rationale="paraphrase"):
    return Classification(
        item_id=item_id,
        is_relevant=is_relevant,
        themes=themes,
        sentiment=sentiment,
        intensity=intensity,
        confidence=0.9,
        rationale=rationale,
    )


def test_irrelevant_items_excluded():
    items = [_item("a", "u1", 10, 1)]
    classifications = [_classification("a", ["battery"], is_relevant=False)]
    themes = aggregate_themes(items, classifications, window_days=30)
    assert themes == []


def test_frequency_and_unique_authors():
    items = [_item("a", "u1", 5, 1), _item("b", "u2", 5, 1), _item("c", "u1", 5, 1)]
    classifications = [
        _classification("a", ["battery drain"]),
        _classification("b", ["battery drain"]),
        _classification("c", ["battery drain"]),
    ]
    themes = aggregate_themes(items, classifications, window_days=30)
    assert len(themes) == 1
    t = themes[0]
    assert t.frequency == 3
    assert t.unique_authors == 2  # u1 posted twice, counted once


def test_more_mentions_ranks_higher():
    items = [
        _item("a", "u1", 5, 1),
        _item("b", "u2", 5, 1),
        _item("c", "u3", 5, 1),
        _item("d", "u4", 5, 1),
    ]
    classifications = [
        _classification("a", ["popular theme"]),
        _classification("b", ["popular theme"]),
        _classification("c", ["popular theme"]),
        _classification("d", ["rare theme"]),
    ]
    themes = aggregate_themes(items, classifications, window_days=30)
    assert themes[0].theme == "popular theme"
    assert themes[0].composite_score > themes[1].composite_score


def test_recent_item_scores_higher_than_old_item_all_else_equal():
    recent = [_item("a", "u1", 10, 1)]
    old = [_item("b", "u2", 10, 300)]
    recent_score = aggregate_themes(recent, [_classification("a", ["t"])], window_days=365)[0]
    old_score = aggregate_themes(old, [_classification("b", ["t"])], window_days=365)[0]
    assert recent_score.composite_score > old_score.composite_score


def test_example_quotes_and_links_from_top_upvoted():
    items = [_item("a", "u1", 1, 1), _item("b", "u2", 100, 1)]
    classifications = [
        _classification("a", ["t"], rationale="low upvote paraphrase"),
        _classification("b", ["t"], rationale="high upvote paraphrase"),
    ]
    themes = aggregate_themes(items, classifications, window_days=30)
    assert themes[0].example_quotes[0] == "high upvote paraphrase"
    assert themes[0].representative_links[0].endswith("/b")
