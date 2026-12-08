from reddit_feedback.reddit_client import _matches_keywords, _time_filter_for_window


def test_time_filter_breakpoints():
    assert _time_filter_for_window(1) == "day"
    assert _time_filter_for_window(7) == "week"
    assert _time_filter_for_window(30) == "month"
    assert _time_filter_for_window(365) == "year"
    assert _time_filter_for_window(400) == "all"


def test_matches_keywords_case_insensitive():
    assert _matches_keywords("The Sync is broken", ["sync"])
    assert not _matches_keywords("Loving the battery life", ["sync", "onboarding"])


def test_matches_keywords_empty_filter_matches_everything():
    assert _matches_keywords("anything at all", [])
