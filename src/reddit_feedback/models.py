"""Core data types shared across the pipeline.

Pull -> Classify -> Aggregate -> Report. Each stage consumes/produces these
types so the stages stay independently testable: the classifier never needs
a live Reddit connection, and aggregation never needs an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class ItemType(str, Enum):
    POST = "post"
    COMMENT = "comment"


@dataclass(frozen=True)
class RawItem:
    """A single post or comment pulled from Reddit, pre-classification."""

    id: str
    type: ItemType
    subreddit: str
    author: str  # "[deleted]" for removed authors
    text: str  # post: title + selftext concatenated; comment: body
    score: int  # upvotes minus downvotes, per Reddit's fuzzed public count
    created_utc: datetime
    permalink: str
    parent_id: str | None  # None for posts; submission/comment id for comments
    is_top_level: bool  # True for posts and top-level comments


@dataclass(frozen=True)
class Classification:
    """LLM output for a single RawItem. One item may map to multiple themes."""

    item_id: str
    is_relevant: bool
    themes: list[str]  # normalized theme labels; empty if not relevant
    sentiment: float  # -1.0 (dealbreaker/very negative) .. 0 (neutral) .. 1.0 (very positive)
    intensity: float  # 0.0 (mild) .. 1.0 (dealbreaker-level intensity), only meaningful if negative
    confidence: float  # 0.0 .. 1.0, model's confidence in this classification
    rationale: str = ""  # short LLM-provided justification, kept for auditability


@dataclass(frozen=True)
class Theme:
    """A single discovered theme from broad taxonomy discovery (no --topic)."""

    name: str
    description: str


@dataclass(frozen=True)
class ThemeScore:
    """Aggregated, ranked view of a single theme across all classified items."""

    theme: str
    composite_score: float
    frequency: int  # number of distinct items raising this theme
    unique_authors: int
    total_upvotes: int
    avg_sentiment: float
    avg_intensity: float
    recency_weight: float  # 0..1, higher = more recent activity
    example_quotes: list[str] = field(default_factory=list)  # paraphrased, not verbatim
    representative_links: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RunMetadata:
    subreddit: str
    keyword_filters: list[str]
    window_days: int
    run_started_at: datetime
    items_pulled: int
    items_classified: int

    @staticmethod
    def now_utc() -> datetime:
        return datetime.now(timezone.utc)
