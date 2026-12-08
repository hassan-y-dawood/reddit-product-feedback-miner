"""CLI entrypoint.

`run` does the full pipeline in one shot: pull -> classify (scoped to a
--topic you give it) -> score -> markdown/JSON report. `pull`, `classify`,
and `report` are the same stages exposed individually, so a pulled run can
be reclassified against a different topic, or reclassified data re-reported
with different top-n, without hitting Reddit or the LLM again.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler

from . import classifier as classifier_mod
from . import report as report_mod
from . import scoring, storage
from .classifier import ClaudeCliNotFoundError
from .config import ConfigError, RedditConfig
from .models import Classification, RunMetadata
from .reddit_client import pull_subreddit

app = typer.Typer(add_completion=False, help="Mine and rank product feedback themes from a subreddit.")
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )


def _print_top_themes(themes, limit: int = 10) -> None:
    for i, t in enumerate(themes[:limit], start=1):
        console.print(f"  {i}. {t.theme} (score={t.composite_score}, mentions={t.frequency})")


@app.command()
def pull(
    subreddit: str = typer.Argument(..., help="Subreddit name, without 'r/' (e.g. ouraring)"),
    window_days: int = typer.Option(365, "--window-days", help="How far back to pull, in days"),
    keyword: Optional[list[str]] = typer.Option(
        None, "--keyword", "-k", help="Only include items matching one of these keywords (repeatable)"
    ),
    post_limit: Optional[int] = typer.Option(
        None, "--post-limit", help="Cap on number of posts pulled (default: no cap within window)"
    ),
    continue_pull: bool = typer.Option(
        False,
        "--continue",
        help="Skip posts already pulled in a prior run for this subreddit, so this fetches "
        "the next batch instead of repeating the same ones",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull posts + comments from a subreddit and save them for classification."""
    _setup_logging(verbose)

    try:
        reddit_config = RedditConfig.from_env()
    except ConfigError as e:
        console.print(f"[red]Config error:[/red] {e}")
        raise typer.Exit(code=1)

    exclude_ids = storage.load_seen_post_ids(subreddit) if continue_pull else None
    if continue_pull:
        console.print(f"[dim]Skipping {len(exclude_ids)} already-pulled posts[/dim]")

    started_at = storage.now_utc()
    out_dir = storage.run_dir(subreddit, started_at)
    raw_path = out_dir / "raw_items.jsonl"
    raw_path.write_text("")

    console.print(f"[bold]Pulling r/{subreddit}[/bold] (window={window_days}d, keywords={keyword or 'none'})")

    try:
        items = pull_subreddit(
            reddit_config,
            subreddit_name=subreddit,
            window_days=window_days,
            keyword_filters=list(keyword) if keyword else None,
            post_limit=post_limit,
            exclude_post_ids=exclude_ids,
            on_item=lambda item: storage.append_raw_item(item, raw_path),
        )
    except Exception as e:
        pulled_so_far = sum(1 for _ in raw_path.open())
        console.print(
            f"[red]Pull failed after {pulled_so_far} items ({e})[/red] -- "
            f"what was fetched is saved at {raw_path}"
        )
        raise typer.Exit(code=1)

    console.print(f"[green]Pulled {len(items)} items[/green] -> {raw_path}")
    console.print(
        f"[dim]Next: `reddit-feedback classify {out_dir} --topic \"...\"`[/dim]"
    )


@app.command()
def classify(
    run_path: str = typer.Argument(..., help="Path to a run directory containing raw_items.jsonl"),
    topic: Optional[str] = typer.Option(
        None, "--topic", "-t", help="What feedback you're looking for, e.g. 'sleep tracking features and battery life'"
    ),
    discover: bool = typer.Option(
        False, "--discover", help="Discover a theme taxonomy from the data instead of using --topic"
    ),
    taxonomy_size: int = typer.Option(
        150, "--taxonomy-size", help="Number of items to sample for taxonomy discovery (only with --discover)"
    ),
    model: str = typer.Option("sonnet", "--model", help="Claude Code model alias (sonnet/opus/haiku)"),
    batch_size: int = typer.Option(20, "--batch-size", help="Items sent to Claude per call"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Classify a pulled run's items for relevance/theme/sentiment against a topic, or --discover a taxonomy."""
    _setup_logging(verbose)

    if bool(topic) == discover:
        console.print("[red]Error:[/red] pass exactly one of --topic or --discover")
        raise typer.Exit(code=1)

    try:
        classifier_mod.ensure_claude_cli_available()
    except ClaudeCliNotFoundError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

    run_dir = Path(run_path)
    raw_path = run_dir / "raw_items.jsonl"
    if not raw_path.exists():
        console.print(f"[red]No raw_items.jsonl found in {run_dir}[/red]")
        raise typer.Exit(code=1)

    items = storage.load_raw_items(raw_path)

    taxonomy = None
    if discover:
        console.print(f"[bold]Discovering taxonomy[/bold] (sampling up to {taxonomy_size} of {len(items)} items)")
        taxonomy = classifier_mod.discover_taxonomy(
            items, sample_size=taxonomy_size, model=model, batch_size=taxonomy_size
        )
        if not taxonomy:
            console.print("[red]Discovery produced no themes -- aborting before classification[/red]")
            raise typer.Exit(code=1)
        storage.save_taxonomy(taxonomy, run_dir / "taxonomy.json")
        console.print(f"[green]Discovered {len(taxonomy)} themes[/green] -> {run_dir / 'taxonomy.json'}")
        for t in taxonomy:
            console.print(f"  - {t.name}: {t.description}")
    else:
        taxonomy_path = run_dir / "taxonomy.json"
        if taxonomy_path.exists():
            taxonomy_path.unlink()

    classifications_path = run_dir / "classifications.jsonl"
    classifications_path.write_text("")  # truncate: this run's classifications start fresh
    results: list[Classification] = []

    def _on_batch(batch: list[Classification]) -> None:
        storage.append_classifications(batch, classifications_path)
        results.extend(batch)

    if discover:
        console.print(f"[bold]Classifying {len(items)} items against discovered taxonomy[/bold]")
        classifier_mod.run_classification(
            items, taxonomy=taxonomy, model=model, batch_size=batch_size, on_batch=_on_batch
        )
    else:
        console.print(f"[bold]Classifying {len(items)} items against topic:[/bold] {topic!r}")
        classifier_mod.run_classification(
            items, topic=topic, model=model, batch_size=batch_size, on_batch=_on_batch
        )
    relevant = sum(1 for c in results if c.is_relevant)
    console.print(
        f"[green]Classified {len(results)} items[/green] ({relevant} relevant) -> {classifications_path}"
    )
    console.print(f"[dim]Next: `reddit-feedback report {run_dir} --subreddit <name> --window-days <n>`[/dim]")


@app.command(name="report")
def report_cmd(
    run_path: str = typer.Argument(..., help="Path to a run directory containing classifications.jsonl"),
    subreddit: str = typer.Option(..., "--subreddit", help="Subreddit name, for the report header"),
    window_days: int = typer.Option(365, "--window-days", help="Window used for the recency weighting"),
    topic: Optional[str] = typer.Option(None, "--topic", "-t", help="Shown at the top of the report"),
    top_n: int = typer.Option(15, "--top-n", help="Number of top themes to include"),
) -> None:
    """Aggregate, score, and render a report for a classified run."""
    run_dir = Path(run_path)
    raw_path = run_dir / "raw_items.jsonl"
    classifications_path = run_dir / "classifications.jsonl"
    if not raw_path.exists() or not classifications_path.exists():
        console.print(f"[red]Expected raw_items.jsonl and classifications.jsonl in {run_dir}[/red]")
        raise typer.Exit(code=1)

    items = storage.load_raw_items(raw_path)
    classifications = storage.load_classifications(classifications_path)
    taxonomy_path = run_dir / "taxonomy.json"
    taxonomy = storage.load_taxonomy(taxonomy_path) if taxonomy_path.exists() else None
    themes = scoring.aggregate_themes(items, classifications, window_days)[:top_n]

    metadata = RunMetadata(
        subreddit=subreddit,
        keyword_filters=[],
        window_days=window_days,
        run_started_at=storage.now_utc(),
        items_pulled=len(items),
        items_classified=len(classifications),
    )
    md_path = run_dir / "report.md"
    json_path = run_dir / "report.json"
    report_mod.write_markdown_report(themes, metadata, md_path, topic=topic, taxonomy=taxonomy)
    report_mod.write_json_report(themes, metadata, json_path, taxonomy=taxonomy)

    console.print(f"[green]Report written[/green] -> {md_path}")
    _print_top_themes(themes)


@app.command()
def combine(
    run_paths: list[str] = typer.Argument(..., help="Two or more run directories to merge"),
    subreddit: str = typer.Option(..., "--subreddit", help="Subreddit name, for the report header"),
    window_days: int = typer.Option(365, "--window-days", help="Window used for the recency weighting"),
    topic: Optional[str] = typer.Option(None, "--topic", "-t", help="Shown at the top of the report"),
    top_n: int = typer.Option(15, "--top-n", help="Number of top themes to include"),
    out: Optional[str] = typer.Option(
        None, "--out", help="Output directory (default: runs/<subreddit>/combined)"
    ),
) -> None:
    """Merge multiple classified runs (e.g. from repeated --continue pulls) into one ranked report."""
    dirs = [Path(p) for p in run_paths]
    items, classifications = storage.merge_runs(dirs)
    if not items:
        console.print(f"[red]No raw_items.jsonl found in any of: {', '.join(run_paths)}[/red]")
        raise typer.Exit(code=1)

    themes = scoring.aggregate_themes(items, classifications, window_days)[:top_n]
    metadata = RunMetadata(
        subreddit=subreddit,
        keyword_filters=[],
        window_days=window_days,
        run_started_at=storage.now_utc(),
        items_pulled=len(items),
        items_classified=len(classifications),
    )

    out_dir = Path(out) if out else storage.RUNS_ROOT / subreddit.lower() / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    storage.save_raw_items(items, out_dir / "raw_items.jsonl")
    storage.save_classifications(classifications, out_dir / "classifications.jsonl")
    report_mod.write_markdown_report(themes, metadata, out_dir / "report.md", topic=topic)
    report_mod.write_json_report(themes, metadata, out_dir / "report.json")

    console.print(
        f"[green]Merged {len(dirs)} runs[/green] ({len(items)} unique items, "
        f"{len(classifications)} classified) -> {out_dir}"
    )
    _print_top_themes(themes)


@app.command()
def run(
    subreddit: str = typer.Argument(..., help="Subreddit name, without 'r/' (e.g. whoop)"),
    topic: Optional[str] = typer.Option(
        None, "--topic", "-t", help="What feedback you're looking for, e.g. 'sleep tracking features and battery life'"
    ),
    discover: bool = typer.Option(
        False, "--discover", help="Discover a theme taxonomy from the data instead of using --topic"
    ),
    taxonomy_size: int = typer.Option(
        150, "--taxonomy-size", help="Number of items to sample for taxonomy discovery (only with --discover)"
    ),
    window_days: int = typer.Option(365, "--window-days", help="How far back to pull, in days"),
    keyword: Optional[list[str]] = typer.Option(
        None,
        "--keyword",
        "-k",
        help="Narrow the Reddit-side pull to posts matching these (repeatable). "
        "Recommended: a handful of words related to --topic.",
    ),
    post_limit: Optional[int] = typer.Option(None, "--post-limit", help="Cap on number of posts pulled"),
    continue_pull: bool = typer.Option(
        False,
        "--continue",
        help="Skip posts already pulled in a prior run for this subreddit, so this fetches "
        "the next batch instead of repeating the same ones",
    ),
    model: str = typer.Option("sonnet", "--model", help="Claude Code model alias (sonnet/opus/haiku)"),
    batch_size: int = typer.Option(20, "--batch-size", help="Items sent to Claude per classification call"),
    top_n: int = typer.Option(15, "--top-n", help="Number of top themes to include in the report"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull, classify against --topic, score, and report -- all in one shot."""
    _setup_logging(verbose)

    if bool(topic) == discover:
        console.print("[red]Error:[/red] pass exactly one of --topic or --discover")
        raise typer.Exit(code=1)

    try:
        reddit_config = RedditConfig.from_env()
        classifier_mod.ensure_claude_cli_available()
    except (ConfigError, ClaudeCliNotFoundError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1)

    exclude_ids = storage.load_seen_post_ids(subreddit) if continue_pull else None
    if continue_pull:
        console.print(f"[dim]Skipping {len(exclude_ids)} already-pulled posts[/dim]")

    started_at = storage.now_utc()
    out_dir = storage.run_dir(subreddit, started_at)
    raw_path = out_dir / "raw_items.jsonl"
    raw_path.write_text("")

    console.print(f"[bold]Pulling r/{subreddit}[/bold] (window={window_days}d, keywords={keyword or 'none'})")
    try:
        items = pull_subreddit(
            reddit_config,
            subreddit_name=subreddit,
            exclude_post_ids=exclude_ids,
            window_days=window_days,
            keyword_filters=list(keyword) if keyword else None,
            post_limit=post_limit,
            on_item=lambda item: storage.append_raw_item(item, raw_path),
        )
    except Exception as e:
        pulled_so_far = sum(1 for _ in raw_path.open())
        console.print(
            f"[red]Pull failed after {pulled_so_far} items ({e})[/red] -- "
            f"what was fetched is saved at {raw_path}. Classify it directly with "
            f"`reddit-feedback classify {out_dir} --topic \"...\"`"
        )
        raise typer.Exit(code=1)
    console.print(f"[green]Pulled {len(items)} items[/green] -> {raw_path}")

    classifications_path = out_dir / "classifications.jsonl"
    classifications_path.write_text("")
    results: list[Classification] = []

    def _on_batch(batch: list[Classification]) -> None:
        storage.append_classifications(batch, classifications_path)
        results.extend(batch)

    taxonomy = None
    if discover:
        console.print(f"[bold]Discovering taxonomy[/bold] (sampling up to {taxonomy_size} of {len(items)} items)")
        taxonomy = classifier_mod.discover_taxonomy(
            items, sample_size=taxonomy_size, model=model, batch_size=taxonomy_size
        )
        if not taxonomy:
            console.print("[red]Discovery produced no themes -- aborting before classification[/red]")
            raise typer.Exit(code=1)
        storage.save_taxonomy(taxonomy, out_dir / "taxonomy.json")
        console.print(f"[green]Discovered {len(taxonomy)} themes[/green] -> {out_dir / 'taxonomy.json'}")
        for t in taxonomy:
            console.print(f"  - {t.name}: {t.description}")
        console.print(f"[bold]Classifying against discovered taxonomy[/bold]")
        classifier_mod.run_classification(
            items, taxonomy=taxonomy, model=model, batch_size=batch_size, on_batch=_on_batch
        )
    else:
        taxonomy_path = out_dir / "taxonomy.json"
        if taxonomy_path.exists():
            taxonomy_path.unlink()
        console.print(f"[bold]Classifying against topic:[/bold] {topic!r}")
        classifier_mod.run_classification(
            items, topic=topic, model=model, batch_size=batch_size, on_batch=_on_batch
        )
    relevant = sum(1 for c in results if c.is_relevant)
    console.print(f"[green]Classified {len(results)} items[/green] ({relevant} relevant)")

    themes = scoring.aggregate_themes(items, results, window_days)[:top_n]
    metadata = RunMetadata(
        subreddit=subreddit,
        keyword_filters=list(keyword) if keyword else [],
        window_days=window_days,
        run_started_at=started_at,
        items_pulled=len(items),
        items_classified=len(results),
    )
    md_path = out_dir / "report.md"
    json_path = out_dir / "report.json"
    report_mod.write_markdown_report(themes, metadata, md_path, topic=topic, taxonomy=taxonomy)
    report_mod.write_json_report(themes, metadata, json_path, taxonomy=taxonomy)

    console.print(f"[bold green]Report written[/bold green] -> {md_path}")
    _print_top_themes(themes)


if __name__ == "__main__":
    app()
