import json
from datetime import datetime, timezone
from pathlib import Path

from typer.testing import CliRunner

from reddit_feedback import storage
from reddit_feedback.cli import app
from reddit_feedback.models import Classification, ItemType, RawItem, Theme

runner = CliRunner()


def _write_run(run_dir: Path) -> None:
    item = RawItem(
        id="item0",
        type=ItemType.COMMENT,
        subreddit="whoop",
        author="u0",
        text="Battery drains overnight.",
        score=5,
        created_utc=datetime.now(timezone.utc),
        permalink="https://reddit.com/item0",
        parent_id=None,
        is_top_level=True,
    )
    storage.save_raw_items([item], run_dir / "raw_items.jsonl")


def test_classify_rejects_both_topic_and_discover(tmp_path, monkeypatch):
    monkeypatch.setattr("reddit_feedback.classifier.ensure_claude_cli_available", lambda: None)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    result = runner.invoke(app, ["classify", str(run_dir), "--topic", "sleep", "--discover"])
    assert result.exit_code == 1


def test_classify_rejects_neither_topic_nor_discover(tmp_path, monkeypatch):
    monkeypatch.setattr("reddit_feedback.classifier.ensure_claude_cli_available", lambda: None)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    result = runner.invoke(app, ["classify", str(run_dir)])
    assert result.exit_code == 1


def test_classify_discover_mode_saves_taxonomy(tmp_path, monkeypatch):
    monkeypatch.setattr("reddit_feedback.classifier.ensure_claude_cli_available", lambda: None)
    monkeypatch.setattr(
        "reddit_feedback.cli.classifier_mod.discover_taxonomy",
        lambda items, sample_size=150, model="sonnet", batch_size=150: [
            Theme(name="battery life", description="desc")
        ],
    )
    monkeypatch.setattr(
        "reddit_feedback.cli.classifier_mod.run_classification",
        lambda items, topic=None, model="sonnet", batch_size=20, on_batch=None, taxonomy=None: [],
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)

    result = runner.invoke(app, ["classify", str(run_dir), "--discover"])

    assert result.exit_code == 0, result.output
    taxonomy_path = run_dir / "taxonomy.json"
    assert taxonomy_path.exists()
    loaded = storage.load_taxonomy(taxonomy_path)
    assert loaded == [Theme(name="battery life", description="desc")]


def test_report_loads_taxonomy_when_present(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    storage.save_classifications(
        [
            Classification(
                item_id="item0",
                is_relevant=True,
                themes=["battery life"],
                sentiment=-0.5,
                intensity=0.4,
                confidence=0.8,
                rationale="Battery drains overnight.",
            )
        ],
        run_dir / "classifications.jsonl",
    )
    storage.save_taxonomy([Theme(name="battery life", description="desc")], run_dir / "taxonomy.json")

    result = runner.invoke(app, ["report", str(run_dir), "--subreddit", "whoop"])

    assert result.exit_code == 0, result.output
    report_text = (run_dir / "report.md").read_text()
    assert "Discovered Taxonomy" in report_text


def test_classify_discover_mode_aborts_when_discovery_yields_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("reddit_feedback.classifier.ensure_claude_cli_available", lambda: None)
    monkeypatch.setattr(
        "reddit_feedback.cli.classifier_mod.discover_taxonomy",
        lambda items, sample_size=150, model="sonnet", batch_size=150: [],
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)

    result = runner.invoke(app, ["classify", str(run_dir), "--discover"])

    assert result.exit_code == 1


def test_classify_topic_mode_clears_stale_taxonomy(tmp_path, monkeypatch):
    monkeypatch.setattr("reddit_feedback.classifier.ensure_claude_cli_available", lambda: None)
    monkeypatch.setattr(
        "reddit_feedback.cli.classifier_mod.run_classification",
        lambda items, topic=None, model="sonnet", batch_size=20, on_batch=None, taxonomy=None: [],
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    storage.save_taxonomy([Theme(name="battery life", description="desc")], run_dir / "taxonomy.json")

    result = runner.invoke(app, ["classify", str(run_dir), "--topic", "sleep"])

    assert result.exit_code == 0, result.output
    assert not (run_dir / "taxonomy.json").exists()
