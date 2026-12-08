from datetime import datetime, timezone

from reddit_feedback.models import RunMetadata, Theme, ThemeScore
from reddit_feedback.report import write_json_report, write_markdown_report

import json


def _metadata():
    return RunMetadata(
        subreddit="whoop",
        keyword_filters=["sleep", "battery"],
        window_days=180,
        run_started_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
        items_pulled=50,
        items_classified=50,
    )


def _theme():
    return ThemeScore(
        theme="battery drain during sleep tracking",
        composite_score=12.5,
        frequency=4,
        unique_authors=3,
        total_upvotes=80,
        avg_sentiment=-0.6,
        avg_intensity=0.7,
        recency_weight=0.9,
        example_quotes=["Battery dies overnight during sleep tracking"],
        representative_links=["https://reddit.com/r/whoop/comments/abc"],
    )


def _taxonomy():
    return [
        Theme(name="battery life", description="Battery drain or charging complaints."),
        Theme(name="Other", description="Doesn't fit any other discovered theme."),
    ]


def test_markdown_report_contains_key_sections(tmp_path):
    path = tmp_path / "report.md"
    write_markdown_report([_theme()], _metadata(), path, topic="sleep and battery")
    text = path.read_text()
    assert "r/whoop" in text
    assert "sleep and battery" in text
    assert "battery drain during sleep tracking" in text
    assert "Battery dies overnight during sleep tracking" in text
    assert "https://reddit.com/r/whoop/comments/abc" in text


def test_markdown_report_handles_no_themes(tmp_path):
    path = tmp_path / "report.md"
    write_markdown_report([], _metadata(), path)
    assert "No relevant themes found" in path.read_text()


def test_json_report_roundtrip(tmp_path):
    path = tmp_path / "report.json"
    write_json_report([_theme()], _metadata(), path)
    payload = json.loads(path.read_text())
    assert payload["metadata"]["subreddit"] == "whoop"
    assert payload["themes"][0]["theme"] == "battery drain during sleep tracking"


def test_markdown_report_includes_taxonomy_legend_when_given(tmp_path):
    path = tmp_path / "report.md"
    write_markdown_report([_theme()], _metadata(), path, taxonomy=_taxonomy())
    text = path.read_text()
    assert "Discovered Taxonomy" in text
    assert "battery life" in text
    assert "Battery drain or charging complaints." in text


def test_markdown_report_omits_taxonomy_legend_when_not_given(tmp_path):
    path = tmp_path / "report.md"
    write_markdown_report([_theme()], _metadata(), path)
    assert "Discovered Taxonomy" not in path.read_text()


def test_json_report_includes_taxonomy_when_given(tmp_path):
    path = tmp_path / "report.json"
    write_json_report([_theme()], _metadata(), path, taxonomy=_taxonomy())
    payload = json.loads(path.read_text())
    assert payload["taxonomy"][0]["name"] == "battery life"


def test_json_report_omits_taxonomy_key_when_not_given(tmp_path):
    path = tmp_path / "report.json"
    write_json_report([_theme()], _metadata(), path)
    payload = json.loads(path.read_text())
    assert "taxonomy" not in payload
