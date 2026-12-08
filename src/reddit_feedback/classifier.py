"""LLM-based relevance/theme/sentiment classification, scoped to a target topic.

Classifies via the local `claude` CLI (Claude Code) rather than the Anthropic
API directly, so it runs on the user's existing Claude subscription (Pro/Max)
instead of requiring a separate pay-per-token API key. Each batch is one
`claude -p` subprocess call with tools disabled and a minimal system prompt
override -- the default Claude Code system prompt alone adds ~180k cached
tokens of overhead per call, which a stripped-down override avoids.

Batches N RawItems per call (never one call per item) and asks for structured
JSON back: one object per item with is_relevant, themes, sentiment,
intensity, confidence, and a paraphrase. Classification output is persisted
immediately per batch (see cli.py's on_batch callback + storage), so
aggregation downstream is pure data-wrangling and never calls the LLM again,
and an interrupted run doesn't lose completed batches.
"""

from __future__ import annotations

import json
import logging
import random
import re
import shutil
import subprocess
from collections.abc import Callable

from .models import Classification, RawItem, Theme

logger = logging.getLogger(__name__)

_MAX_ITEM_CHARS = 800
_DEFAULT_MODEL = "sonnet"
_CLAUDE_TIMEOUT_SECONDS = 180

_SYSTEM_PROMPT = """You are a JSON classification engine analyzing Reddit posts/comments \
from a product subreddit to extract product feedback relevant to a specific topic a product \
manager cares about.

For EACH item given, decide:
- is_relevant: true only if the item expresses an actual opinion, complaint, praise, or \
experience related to the target topic below. General chit-chat, off-topic discussion, or \
mentions of unrelated features are NOT relevant, even if the topic's keywords appear in passing.
- themes: 1-3 short, normalized sub-theme labels within the target topic (e.g. "battery drain \
during sleep tracking", "sleep stage accuracy", "sleep score inconsistency"). Reuse an \
existing sub-theme label if one already fits instead of inventing a near-duplicate. Empty list \
if not relevant.
- sentiment: -1.0 (extremely negative / dealbreaker) to 1.0 (extremely positive), 0 = neutral.
- intensity: 0.0 (mild) to 1.0 (extreme / dealbreaker-level) -- how strongly the person feels.
- confidence: 0.0-1.0, your confidence in this classification.
- paraphrase: a SHORT (under 25 words) paraphrase, in your own words, of what the person is \
saying about the topic. Never quote their exact wording. Empty string if not relevant.

Respond with ONLY a JSON array, one object per input item, in the same order given, each with \
keys: item_id, is_relevant, themes, sentiment, intensity, confidence, paraphrase. No prose \
before or after the array. No markdown code fences."""

_DISCOVERY_SYSTEM_PROMPT = """You are a JSON analysis engine reading a sample of Reddit posts/comments \
from a product subreddit to identify recurring product feedback themes -- pain points, feature \
requests, UX complaints, and praise -- expressed across the sample.

Propose 15-30 normalized theme labels covering the product feedback you see (e.g. "battery life", \
"app sync reliability", "pricing complaints"). Skip themes that are purely off-topic chit-chat with \
no product opinion. Each theme should be short (a few words) and distinct from the others -- don't \
propose near-duplicates.

Respond with ONLY a JSON array, each object with keys: name (short theme label), description (one \
sentence explaining what falls under this theme). No prose before or after the array. No markdown \
code fences."""

_OTHER_THEME = Theme(name="Other", description="Doesn't fit any other discovered theme.")

_DISCOVERY_CLASSIFY_SYSTEM_PROMPT = """You are a JSON classification engine analyzing Reddit posts/comments \
from a product subreddit to extract product feedback against a fixed taxonomy of themes.

For EACH item given, decide:
- is_relevant: true if the item expresses an opinion, complaint, praise, or experience about the \
product/service in any respect. General chit-chat, off-topic discussion, or pure questions with no \
opinion expressed are NOT relevant.
- themes: 1-3 theme labels for this item, chosen ONLY from the taxonomy given below (use the exact \
theme name as written). Use "Other" if nothing else fits. Empty list if not relevant.
- sentiment: -1.0 (extremely negative / dealbreaker) to 1.0 (extremely positive), 0 = neutral.
- intensity: 0.0 (mild) to 1.0 (extreme / dealbreaker-level) -- how strongly the person feels.
- confidence: 0.0-1.0, your confidence in this classification.
- paraphrase: a SHORT (under 25 words) paraphrase, in your own words, of what the person is saying \
about the topic. Never quote their exact wording. Empty string if not relevant.

Respond with ONLY a JSON array, one object per input item, in the same order given, each with \
keys: item_id, is_relevant, themes, sentiment, intensity, confidence, paraphrase. No prose \
before or after the array. No markdown code fences."""


def _format_taxonomy(taxonomy: list[Theme]) -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in taxonomy)


class ClaudeCliNotFoundError(RuntimeError):
    """Raised when the `claude` CLI isn't available on PATH."""


def ensure_claude_cli_available() -> None:
    if shutil.which("claude") is None:
        raise ClaudeCliNotFoundError(
            "The `claude` CLI was not found on PATH. Install/log into Claude Code "
            "(https://claude.com/claude-code) -- classification runs through it using "
            "your existing Claude subscription rather than a separate API key."
        )


def _format_batch(items: list[RawItem]) -> str:
    lines = []
    for item in items:
        text = item.text.strip().replace("\n", " ")
        if len(text) > _MAX_ITEM_CHARS:
            text = text[:_MAX_ITEM_CHARS] + "..."
        lines.append(f"- item_id: {item.id}\n  type: {item.type.value}\n  text: {text}")
    return "\n".join(lines)


def _extract_json_array(raw: str) -> list[dict]:
    raw = raw.strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON array found in model output: {raw[:200]!r}")
    return json.loads(match.group(0))


def _call_claude_cli(prompt: str, model: str, system_prompt: str = _SYSTEM_PROMPT) -> str:
    """Run one `claude -p` call, authenticated via the user's existing Claude
    Code login rather than an API key. Tools are disabled and the system
    prompt is overridden to keep each call's overhead small."""
    proc = subprocess.run(
        [
            "claude",
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--system-prompt",
            system_prompt,
            "--model",
            model,
            "--strict-mcp-config",
            "--no-session-persistence",
        ],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=_CLAUDE_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI exited {proc.returncode}: {proc.stderr[:500]}")
    payload = json.loads(proc.stdout)
    if payload.get("is_error"):
        raise RuntimeError(f"claude CLI reported an error: {str(payload.get('result', ''))[:500]}")
    return payload["result"]


def classify_batch(
    items: list[RawItem],
    topic: str | None = None,
    model: str = _DEFAULT_MODEL,
    taxonomy: list[Theme] | None = None,
) -> list[Classification]:
    if not items:
        return []
    if (topic is None) == (taxonomy is None):
        raise ValueError("Exactly one of `topic` or `taxonomy` must be given.")

    if taxonomy is not None:
        prompt = f"Taxonomy:\n{_format_taxonomy(taxonomy)}\n\nItems:\n{_format_batch(items)}"
        raw_text = _call_claude_cli(prompt, model, system_prompt=_DISCOVERY_CLASSIFY_SYSTEM_PROMPT)
    else:
        prompt = f"Target topic: {topic}\n\nItems:\n{_format_batch(items)}"
        raw_text = _call_claude_cli(prompt, model, system_prompt=_SYSTEM_PROMPT)

    parsed = _extract_json_array(raw_text)

    valid_ids = {item.id for item in items}
    results = []
    for entry in parsed:
        item_id = entry.get("item_id")
        if item_id not in valid_ids:
            continue
        results.append(
            Classification(
                item_id=item_id,
                is_relevant=bool(entry.get("is_relevant", False)),
                themes=[str(t) for t in entry.get("themes", [])],
                sentiment=float(entry.get("sentiment", 0.0)),
                intensity=float(entry.get("intensity", 0.0)),
                confidence=float(entry.get("confidence", 0.0)),
                rationale=str(entry.get("paraphrase", "")),
            )
        )
    return results


def run_classification(
    items: list[RawItem],
    topic: str | None = None,
    model: str = _DEFAULT_MODEL,
    batch_size: int = 20,
    on_batch: Callable[[list[Classification]], None] | None = None,
    taxonomy: list[Theme] | None = None,
) -> list[Classification]:
    """Classify all items in batches, scoped to `topic` or, in discovery
    mode, to a fixed `taxonomy` (exactly one of the two must be given).

    If `on_batch` is given, it's called with each batch's results as they
    complete (used by the CLI to persist progressively) instead of relying
    on the full return value, so a crash partway through doesn't lose
    already-classified batches.
    """
    if (topic is None) == (taxonomy is None):
        raise ValueError("Exactly one of `topic` or `taxonomy` must be given.")

    ensure_claude_cli_available()
    all_results: list[Classification] = []
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        logger.info("Classifying items %d-%d of %d", i, i + len(batch), len(items))
        try:
            batch_results = classify_batch(batch, topic=topic, model=model, taxonomy=taxonomy)
        except Exception:
            logger.exception("Batch classification failed for items %d-%d, skipping", i, i + len(batch))
            continue
        all_results.extend(batch_results)
        if on_batch:
            on_batch(batch_results)
    return all_results


def discover_taxonomy(
    items: list[RawItem],
    sample_size: int = 150,
    model: str = _DEFAULT_MODEL,
    batch_size: int = 150,
) -> list[Theme]:
    """Pass 1 of broad taxonomy discovery: sample items, ask the model to
    propose recurring feedback themes, dedupe by normalized name across
    batches, and always append an "Other" catch-all for pass 2 to fall
    back on."""
    if not items:
        return []

    sample = items if len(items) <= sample_size else random.sample(items, sample_size)

    proposals: dict[str, Theme] = {}
    for i in range(0, len(sample), batch_size):
        batch = sample[i : i + batch_size]
        prompt = f"Items:\n{_format_batch(batch)}"
        try:
            raw_text = _call_claude_cli(prompt, model, system_prompt=_DISCOVERY_SYSTEM_PROMPT)
            parsed = _extract_json_array(raw_text)
        except Exception:
            logger.exception("Discovery batch failed for items %d-%d, skipping", i, i + len(batch))
            continue
        for entry in parsed:
            name = str(entry.get("name", "")).strip()
            if not name or name.lower() == "other":
                continue
            key = name.lower()
            if key not in proposals:
                proposals[key] = Theme(name=name, description=str(entry.get("description", "")).strip())

    if not proposals:
        return []

    themes = list(proposals.values())
    themes.append(_OTHER_THEME)
    return themes
