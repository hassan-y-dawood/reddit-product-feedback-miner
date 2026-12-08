"""Theme aggregation and composite scoring.

Pure data-wrangling over stored RawItems + Classifications -- no LLM calls.
Classification output is already structured (theme, sentiment, intensity,
confidence, paraphrase per item), so this stage just groups by theme and
computes a ranking.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone

from .models import Classification, RawItem, ThemeScore

_MAX_EXAMPLE_QUOTES = 3
_MAX_REPRESENTATIVE_LINKS = 3
# Recency never fully zeroes out a theme's score just for being older within
# the window -- a frequent long-standing complaint still matters, just less
# than the same complaint spiking right now.
_MIN_RECENCY_FACTOR = 0.25


def aggregate_themes(
    items: list[RawItem],
    classifications: list[Classification],
    window_days: int,
) -> list[ThemeScore]:
    items_by_id = {item.id: item for item in items}
    now = datetime.now(timezone.utc)

    theme_entries: dict[str, list[tuple[RawItem, Classification]]] = defaultdict(list)
    for c in classifications:
        if not c.is_relevant:
            continue
        item = items_by_id.get(c.item_id)
        if item is None:
            continue
        for theme in c.themes:
            theme_entries[theme].append((item, c))

    scores: list[ThemeScore] = []
    for theme, entries in theme_entries.items():
        unique_authors = {item.author for item, _ in entries}
        total_upvotes = sum(max(item.score, 0) for item, _ in entries)
        avg_sentiment = sum(c.sentiment for _, c in entries) / len(entries)
        avg_intensity = sum(c.intensity for _, c in entries) / len(entries)

        recency_weights = []
        for item, _ in entries:
            age_days = (now - item.created_utc).total_seconds() / 86400
            recency_weights.append(max(0.0, 1.0 - age_days / max(window_days, 1)))
        avg_recency = sum(recency_weights) / len(recency_weights)

        composite = (
            len(entries)
            * len(unique_authors)
            * (_MIN_RECENCY_FACTOR + (1 - _MIN_RECENCY_FACTOR) * avg_recency)
            * math.log1p(total_upvotes)
            * (1.0 + avg_intensity)
        )

        top_by_upvotes = sorted(entries, key=lambda pair: pair[0].score, reverse=True)
        example_quotes = [
            c.rationale for _, c in top_by_upvotes[:_MAX_EXAMPLE_QUOTES] if c.rationale
        ]
        representative_links = [
            item.permalink for item, _ in top_by_upvotes[:_MAX_REPRESENTATIVE_LINKS]
        ]

        scores.append(
            ThemeScore(
                theme=theme,
                composite_score=round(composite, 2),
                frequency=len(entries),
                unique_authors=len(unique_authors),
                total_upvotes=total_upvotes,
                avg_sentiment=round(avg_sentiment, 2),
                avg_intensity=round(avg_intensity, 2),
                recency_weight=round(avg_recency, 2),
                example_quotes=example_quotes,
                representative_links=representative_links,
            )
        )

    scores.sort(key=lambda s: s.composite_score, reverse=True)
    return scores
