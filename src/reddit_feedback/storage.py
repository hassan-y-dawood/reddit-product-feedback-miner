"""JSONL persistence for each pipeline stage.

Every run gets its own directory under `runs/<subreddit>/<timestamp>/`.
Raw items and classifications are stored as JSONL (one JSON object per line)
so the classify stage can resume/replay against an existing pull without
re-hitting the Reddit API, and so aggregation is pure data-wrangling over
files rather than another network round trip -- see the project's scoring
methodology, which depends on classification output being auditable.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import Classification, ItemType, RawItem, Theme

RUNS_ROOT = Path("runs")


def run_dir(subreddit: str, started_at: datetime) -> Path:
    stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    path = RUNS_ROOT / subreddit.lower() / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_seen_post_ids(subreddit: str) -> set[str]:
    """Post IDs already pulled in any prior run for this subreddit.

    Scans every runs/<subreddit>/<timestamp>/raw_items.jsonl on disk. Used
    to skip re-pulling the same posts on a follow-up run (see
    reddit_client.pull_subreddit's exclude_post_ids).
    """
    subreddit_dir = RUNS_ROOT / subreddit.lower()
    if not subreddit_dir.exists():
        return set()

    seen: set[str] = set()
    for raw_path in subreddit_dir.glob("*/raw_items.jsonl"):
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("type") == ItemType.POST.value:
                    seen.add(entry["id"])
    return seen


def _raw_item_to_json(item: RawItem) -> dict:
    d = asdict(item)
    d["type"] = item.type.value
    d["created_utc"] = item.created_utc.isoformat()
    return d


def _raw_item_from_json(d: dict) -> RawItem:
    return RawItem(
        id=d["id"],
        type=ItemType(d["type"]),
        subreddit=d["subreddit"],
        author=d["author"],
        text=d["text"],
        score=d["score"],
        created_utc=datetime.fromisoformat(d["created_utc"]),
        permalink=d["permalink"],
        parent_id=d["parent_id"],
        is_top_level=d["is_top_level"],
    )


def save_raw_items(items: list[RawItem], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(_raw_item_to_json(item)) + "\n")


def append_raw_item(item: RawItem, path: Path) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_raw_item_to_json(item)) + "\n")


def load_raw_items(path: Path) -> list[RawItem]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(_raw_item_from_json(json.loads(line)))
    return items


def _classification_to_json(c: Classification) -> dict:
    return asdict(c)


def _classification_from_json(d: dict) -> Classification:
    return Classification(
        item_id=d["item_id"],
        is_relevant=d["is_relevant"],
        themes=d["themes"],
        sentiment=d["sentiment"],
        intensity=d["intensity"],
        confidence=d["confidence"],
        rationale=d.get("rationale", ""),
    )


def save_classifications(classifications: list[Classification], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in classifications:
            f.write(json.dumps(_classification_to_json(c)) + "\n")


def append_classifications(classifications: list[Classification], path: Path) -> None:
    with path.open("a", encoding="utf-8") as f:
        for c in classifications:
            f.write(json.dumps(_classification_to_json(c)) + "\n")


def load_classifications(path: Path) -> list[Classification]:
    classifications = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                classifications.append(_classification_from_json(json.loads(line)))
    return classifications


def save_taxonomy(taxonomy: list[Theme], path: Path) -> None:
    payload = [asdict(t) for t in taxonomy]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_taxonomy(path: Path) -> list[Theme]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Theme(name=d["name"], description=d["description"]) for d in payload]


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def merge_runs(run_dirs: list[Path]) -> tuple[list[RawItem], list[Classification]]:
    """Combine raw_items + classifications across multiple run directories.

    Dedupes by id (first occurrence wins) so overlapping pulls -- e.g. two
    runs against the same subreddit before --continue was used consistently
    -- don't double-count a theme's frequency/unique-author numbers.
    """
    items_by_id: dict[str, RawItem] = {}
    classifications_by_id: dict[str, Classification] = {}

    for run_dir_path in run_dirs:
        raw_path = run_dir_path / "raw_items.jsonl"
        if raw_path.exists():
            for item in load_raw_items(raw_path):
                items_by_id.setdefault(item.id, item)

        classifications_path = run_dir_path / "classifications.jsonl"
        if classifications_path.exists():
            for c in load_classifications(classifications_path):
                classifications_by_id.setdefault(c.item_id, c)

    return list(items_by_id.values()), list(classifications_by_id.values())
