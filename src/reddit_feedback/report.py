"""Markdown/JSON report rendering from ranked ThemeScores."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .models import RunMetadata, Theme, ThemeScore


def write_json_report(
    themes: list[ThemeScore],
    metadata: RunMetadata,
    path: Path,
    taxonomy: list[Theme] | None = None,
) -> None:
    payload = {
        "metadata": {
            "subreddit": metadata.subreddit,
            "keyword_filters": metadata.keyword_filters,
            "window_days": metadata.window_days,
            "run_started_at": metadata.run_started_at.isoformat(),
            "items_pulled": metadata.items_pulled,
            "items_classified": metadata.items_classified,
        },
        "themes": [asdict(t) for t in themes],
    }
    if taxonomy is not None:
        payload["taxonomy"] = [asdict(t) for t in taxonomy]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_markdown_report(
    themes: list[ThemeScore],
    metadata: RunMetadata,
    path: Path,
    topic: str | None = None,
    taxonomy: list[Theme] | None = None,
) -> None:
    lines = [f"# Feedback report: r/{metadata.subreddit}", ""]
    if topic:
        lines.append(f"**Target topic:** {topic}")
    lines.append(f"**Window:** last {metadata.window_days} days")
    lines.append(
        f"**Items pulled / classified:** {metadata.items_pulled} / {metadata.items_classified}"
    )
    lines.append(f"**Run date:** {metadata.run_started_at.date().isoformat()}")
    lines.append("")

    if taxonomy:
        lines.append("## Discovered Taxonomy")
        lines.append("")
        for t in sorted(taxonomy, key=lambda x: x.name.lower()):
            lines.append(f"- **{t.name}** — {t.description}")
        lines.append("")

    if not themes:
        lines.append("_No relevant themes found._")
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    lines.append("| Rank | Theme | Score | Mentions | Unique voices | Total upvotes | Avg sentiment |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, t in enumerate(themes, start=1):
        lines.append(
            f"| {i} | {t.theme} | {t.composite_score} | {t.frequency} | "
            f"{t.unique_authors} | {t.total_upvotes} | {t.avg_sentiment:+.2f} |"
        )
    lines.append("")

    for i, t in enumerate(themes, start=1):
        lines.append(f"## {i}. {t.theme}")
        lines.append("")
        lines.append(
            f"Score **{t.composite_score}** — {t.frequency} mentions from {t.unique_authors} "
            f"unique users, {t.total_upvotes} total upvotes, avg sentiment {t.avg_sentiment:+.2f}, "
            f"avg intensity {t.avg_intensity:.2f}."
        )
        lines.append("")
        if t.example_quotes:
            lines.append("**What people are saying (paraphrased):**")
            for q in t.example_quotes:
                lines.append(f"- {q}")
            lines.append("")
        if t.representative_links:
            lines.append("**Representative threads:**")
            for link in t.representative_links:
                lines.append(f"- {link}")
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
