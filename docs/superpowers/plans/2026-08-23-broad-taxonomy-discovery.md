# Broad Taxonomy Discovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `--discover` mode to `classify`/`run` that discovers a theme taxonomy directly from a subreddit's pulled items (no `--topic` needed), via a two-pass LLM classification.

**Architecture:** Pass 1 samples ~150 items and asks the `claude` CLI to propose a taxonomy of 15-30 themes + descriptions, saved as `taxonomy.json`. Pass 2 runs the existing batched classification loop unchanged in structure, with a discovery-mode prompt that constrains `themes` to the fixed taxonomy (plus an "Other" catch-all) instead of a free `--topic`. Output is still `Classification` objects, so `scoring.py` needs no changes.

**Tech Stack:** Python 3.10+, typer (CLI), pytest + monkeypatch (tests), local `claude` CLI subprocess (classification backend, no network SDK).

**Spec:** [docs/superpowers/specs/2026-08-23-broad-taxonomy-discovery-design.md](../specs/2026-08-23-broad-taxonomy-discovery-design.md)

## Global Constraints

- Exactly one of `--topic` / `--discover` must be given to `classify` and `run`; validate before any Reddit/LLM call, exit code 1 on violation (per spec's "Error handling" section).
- Discovery taxonomy target size: 15-30 themes, plus an always-appended `"Other"` catch-all.
- Discovery sample size: 150 items by default (`--taxonomy-size`), or all items if fewer are available.
- `combine` does not reconcile taxonomies across separately-discovered runs — out of scope for this plan (spec's Non-goals).
- No changes to `scoring.py`, `reddit_client.py`, or `config.py` — `Classification`/`ThemeScore` shapes are unchanged.

---

### Task 1: `Theme` model + taxonomy storage

**Files:**
- Modify: `src/reddit_feedback/models.py`
- Modify: `src/reddit_feedback/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: nothing new (uses existing `dataclass`/`json`/`Path` patterns already in `storage.py`)
- Produces: `Theme(name: str, description: str)` dataclass in `models.py`; `storage.save_taxonomy(taxonomy: list[Theme], path: Path) -> None` and `storage.load_taxonomy(path: Path) -> list[Theme]` — later tasks (classifier, cli, report) depend on these exact names/signatures.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_storage.py`:

```python
from reddit_feedback.models import Theme


def test_taxonomy_roundtrip(tmp_path):
    taxonomy = [
        Theme(name="battery life", description="Complaints or praise about battery drain or charging."),
        Theme(name="Other", description="Doesn't fit any other discovered theme."),
    ]
    path = tmp_path / "taxonomy.json"
    storage.save_taxonomy(taxonomy, path)
    loaded = storage.load_taxonomy(path)
    assert loaded == taxonomy
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_storage.py::test_taxonomy_roundtrip -v`
Expected: FAIL with `ImportError: cannot import name 'Theme'` (or `AttributeError: module 'storage' has no attribute 'save_taxonomy'` once the import is fixed manually to check both failures separately — either way, it must fail before Step 3).

- [ ] **Step 3: Add the `Theme` dataclass**

In `src/reddit_feedback/models.py`, after the `Classification` dataclass (around line 47), add:

```python
@dataclass(frozen=True)
class Theme:
    """A single discovered theme from broad taxonomy discovery (no --topic)."""

    name: str
    description: str
```

- [ ] **Step 4: Add taxonomy storage functions**

In `src/reddit_feedback/storage.py`:
- Add `Theme` to the import from `.models` (line 18): `from .models import Classification, ItemType, RawItem, Theme`
- Add, after `load_classifications` (after line 132):

```python
def save_taxonomy(taxonomy: list[Theme], path: Path) -> None:
    payload = [asdict(t) for t in taxonomy]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_taxonomy(path: Path) -> list[Theme]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Theme(name=d["name"], description=d["description"]) for d in payload]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_storage.py::test_taxonomy_roundtrip -v`
Expected: PASS

- [ ] **Step 6: Run the full test suite to check nothing broke**

Run: `pytest -q`
Expected: all existing tests still PASS (this task only adds new code)

- [ ] **Step 7: Commit**

```bash
git add src/reddit_feedback/models.py src/reddit_feedback/storage.py tests/test_storage.py
git commit -m "feat: add Theme model and taxonomy.json storage"
```

---

### Task 2: `discover_taxonomy` (pass 1)

**Files:**
- Modify: `src/reddit_feedback/classifier.py`
- Test: `tests/test_classifier.py`

**Interfaces:**
- Consumes: `Theme` from `.models` (Task 1); existing `_call_claude_cli`, `_extract_json_array`, `_format_batch`, `RawItem`, `logger`.
- Produces: `discover_taxonomy(items: list[RawItem], sample_size: int = 150, model: str = _DEFAULT_MODEL, batch_size: int = 20) -> list[Theme]` — Task 5 (CLI) calls this directly. Also produces the refactored `_call_claude_cli(prompt: str, model: str, system_prompt: str = _SYSTEM_PROMPT) -> str` signature — Task 3 depends on this new `system_prompt` parameter to select the discovery-classify prompt variant.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_classifier.py`:

```python
from reddit_feedback.classifier import discover_taxonomy
from reddit_feedback.models import Theme


def _items(n: int) -> list[RawItem]:
    return [
        RawItem(
            id=f"item{i}",
            type=ItemType.COMMENT,
            subreddit="whoop",
            author=f"u{i}",
            text=f"Comment number {i} about the product.",
            score=1,
            created_utc=datetime.now(timezone.utc),
            permalink=f"https://reddit.com/{i}",
            parent_id=None,
            is_top_level=True,
        )
        for i in range(n)
    ]


def test_discover_taxonomy_parses_and_appends_other(monkeypatch):
    monkeypatch.setattr(
        "reddit_feedback.classifier._call_claude_cli",
        lambda prompt, model, system_prompt=None: (
            '[{"name": "battery life", "description": "Battery drain complaints."},'
            ' {"name": "sync reliability", "description": "App sync issues."}]'
        ),
    )
    themes = discover_taxonomy(_items(5), sample_size=150)
    names = [t.name for t in themes]
    assert names == ["battery life", "sync reliability", "Other"]
    assert all(isinstance(t, Theme) for t in themes)


def test_discover_taxonomy_dedupes_across_batches(monkeypatch):
    calls = {"n": 0}

    def fake_call(prompt, model, system_prompt=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return '[{"name": "battery life", "description": "First description."}]'
        return '[{"name": "battery life", "description": "Duplicate, should be ignored."}, {"name": "pricing", "description": "Cost complaints."}]'

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    themes = discover_taxonomy(_items(25), sample_size=150, batch_size=20)
    names = [t.name for t in themes]
    assert names == ["battery life", "pricing", "Other"]
    battery = next(t for t in themes if t.name == "battery life")
    assert battery.description == "First description."


def test_discover_taxonomy_samples_when_more_items_than_sample_size(monkeypatch):
    seen_prompts = []

    def fake_call(prompt, model, system_prompt=None):
        seen_prompts.append(prompt)
        return "[]"

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    discover_taxonomy(_items(200), sample_size=50, batch_size=50)
    total_items_seen = sum(p.count("item_id:") for p in seen_prompts)
    assert total_items_seen == 50


def test_discover_taxonomy_empty_items_returns_empty_list():
    assert discover_taxonomy([], sample_size=150) == []


def test_discover_taxonomy_skips_failed_batch(monkeypatch, caplog):
    def fake_call(prompt, model, system_prompt=None):
        raise RuntimeError("claude CLI exited 1")

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    themes = discover_taxonomy(_items(5), sample_size=150)
    assert themes == [Theme(name="Other", description="Doesn't fit any other discovered theme.")]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_classifier.py -k discover_taxonomy -v`
Expected: FAIL with `ImportError: cannot import name 'discover_taxonomy'`

- [ ] **Step 3: Refactor `_call_claude_cli` to accept a system prompt**

In `src/reddit_feedback/classifier.py`, replace the existing `_call_claude_cli` function (lines 89-118) with:

```python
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
```

(Existing callers pass only `prompt, model` positionally, which still works since `system_prompt` defaults to `_SYSTEM_PROMPT`.)

- [ ] **Step 4: Add the discovery system prompt and `discover_taxonomy`**

In `src/reddit_feedback/classifier.py`, add `import random` to the imports at the top (after `import re`), and add after the existing `_SYSTEM_PROMPT` constant (after line 55):

```python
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
```

Add `Theme` to the existing `from .models import Classification, RawItem` line (line 27), making it `from .models import Classification, RawItem, Theme`.

Then add, after `run_classification` at the end of the file:

```python
def discover_taxonomy(
    items: list[RawItem],
    sample_size: int = 150,
    model: str = _DEFAULT_MODEL,
    batch_size: int = 20,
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

    themes = list(proposals.values())
    themes.append(_OTHER_THEME)
    return themes
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_classifier.py -k discover_taxonomy -v`
Expected: all 5 PASS

- [ ] **Step 6: Run the full test suite**

Run: `pytest -q`
Expected: all tests PASS

- [ ] **Step 7: Commit**

```bash
git add src/reddit_feedback/classifier.py tests/test_classifier.py
git commit -m "feat: add discover_taxonomy pass-1 discovery"
```

---

### Task 3: Discovery-mode classification (pass 2)

**Files:**
- Modify: `src/reddit_feedback/classifier.py`
- Test: `tests/test_classifier.py`

**Interfaces:**
- Consumes: `Theme` (Task 1), `_call_claude_cli(prompt, model, system_prompt=...)` (Task 2), existing `_extract_json_array`, `_format_batch`, `Classification`.
- Produces: `classify_batch(items: list[RawItem], topic: str | None = None, model: str = _DEFAULT_MODEL, taxonomy: list[Theme] | None = None) -> list[Classification]` and `run_classification(items, topic: str | None = None, model=_DEFAULT_MODEL, batch_size=20, on_batch=None, taxonomy: list[Theme] | None = None) -> list[Classification]` — Task 5 (CLI) calls both with either `topic=` or `taxonomy=` set, never both, never neither.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_classifier.py`:

```python
from reddit_feedback.classifier import classify_batch, run_classification


def test_classify_batch_requires_exactly_one_of_topic_or_taxonomy():
    with pytest.raises(ValueError):
        classify_batch(_items(1), topic=None, taxonomy=None)
    with pytest.raises(ValueError):
        classify_batch(_items(1), topic="sleep", taxonomy=[Theme(name="Other", description="")])


def test_classify_batch_discovery_mode_uses_taxonomy_prompt(monkeypatch):
    captured = {}

    def fake_call(prompt, model, system_prompt=None):
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        return '[{"item_id": "item0", "is_relevant": true, "themes": ["battery life"], "sentiment": -0.5, "intensity": 0.4, "confidence": 0.8, "paraphrase": "Battery drains fast."}]'

    monkeypatch.setattr("reddit_feedback.classifier._call_claude_cli", fake_call)
    taxonomy = [Theme(name="battery life", description="Battery drain complaints."), Theme(name="Other", description="Catch-all.")]
    results = classify_batch(_items(1), taxonomy=taxonomy)

    assert results[0].themes == ["battery life"]
    assert "battery life: Battery drain complaints." in captured["prompt"]
    assert captured["system_prompt"] != None
    assert "taxonomy" in captured["system_prompt"].lower()


def test_run_classification_discovery_mode_passes_taxonomy_through(monkeypatch):
    monkeypatch.setattr(
        "reddit_feedback.classifier._call_claude_cli",
        lambda prompt, model, system_prompt=None: "[]",
    )
    taxonomy = [Theme(name="Other", description="Catch-all.")]
    results = run_classification(_items(1), taxonomy=taxonomy)
    assert results == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_classifier.py -k "classify_batch_requires or discovery_mode" -v`
Expected: FAIL (`TypeError: classify_batch() got an unexpected keyword argument 'taxonomy'`)

- [ ] **Step 3: Add the discovery-classify system prompt and taxonomy formatting**

In `src/reddit_feedback/classifier.py`, add after `_OTHER_THEME` (from Task 2):

```python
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
```

- [ ] **Step 4: Update `classify_batch` to support taxonomy mode**

Replace the existing `classify_batch` function (lines 121-148) with:

```python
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
```

- [ ] **Step 5: Update `run_classification` to accept and forward `taxonomy`**

Replace the existing `run_classification` function (lines 151-178) with:

```python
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
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_classifier.py -v`
Expected: all PASS (both new tests and pre-existing ones — `classify_batch` calls elsewhere in the test file don't exist yet per Task 2's read, so nothing else should break)

- [ ] **Step 7: Run the full test suite**

Run: `pytest -q`
Expected: all tests PASS

- [ ] **Step 8: Commit**

```bash
git add src/reddit_feedback/classifier.py tests/test_classifier.py
git commit -m "feat: add discovery-mode (taxonomy-constrained) classification"
```

---

### Task 4: Taxonomy legend in reports

**Files:**
- Modify: `src/reddit_feedback/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `Theme` (Task 1), existing `RunMetadata`, `ThemeScore`.
- Produces: `write_markdown_report(themes, metadata, path, topic=None, taxonomy: list[Theme] | None = None)` and `write_json_report(themes, metadata, path, taxonomy: list[Theme] | None = None)` — Task 5 (CLI) calls both with `taxonomy=` when a `taxonomy.json` exists for the run.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_report.py`:

```python
from reddit_feedback.models import Theme


def _taxonomy():
    return [
        Theme(name="battery life", description="Battery drain or charging complaints."),
        Theme(name="Other", description="Doesn't fit any other discovered theme."),
    ]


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_report.py -k taxonomy -v`
Expected: FAIL (`TypeError: write_markdown_report() got an unexpected keyword argument 'taxonomy'`)

- [ ] **Step 3: Update `report.py`**

In `src/reddit_feedback/report.py`, add `Theme` to the import (line 9): `from .models import RunMetadata, Theme, ThemeScore`.

Replace `write_json_report` (lines 12-24) with:

```python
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
```

Replace the `write_markdown_report` signature and header section (lines 27-41) with:

```python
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
```

(The rest of the function — the `if not themes:` early-return and the ranked-themes table/sections — stays unchanged, immediately following this block.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_report.py -v`
Expected: all PASS

- [ ] **Step 5: Run the full test suite**

Run: `pytest -q`
Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/reddit_feedback/report.py tests/test_report.py
git commit -m "feat: render discovered taxonomy legend in reports"
```

---

### Task 5: CLI wiring (`--discover`, `--taxonomy-size`)

**Files:**
- Modify: `src/reddit_feedback/cli.py`
- Test: `tests/test_cli.py` (new)

**Interfaces:**
- Consumes: `classifier_mod.discover_taxonomy` (Task 2), `classifier_mod.run_classification(topic=, taxonomy=)` (Task 3), `storage.save_taxonomy`/`load_taxonomy` (Task 1), `report_mod.write_markdown_report(taxonomy=)`/`write_json_report(taxonomy=)` (Task 4).
- Produces: `classify` and `run` CLI commands accept `--discover`/`--taxonomy-size`; `report` auto-detects and loads `taxonomy.json` from the run dir. Nothing downstream of this task.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cli.py`:

```python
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
        lambda items, sample_size=150, model="sonnet": [Theme(name="battery life", description="desc")],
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `--discover` is not a recognized option yet (typer usage error), `taxonomy.json` never written, report never includes a taxonomy section.

- [ ] **Step 3: Update the `classify` command**

In `src/reddit_feedback/cli.py`, replace the `classify` command (lines 107-149) with:

```python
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
        taxonomy = classifier_mod.discover_taxonomy(items, sample_size=taxonomy_size, model=model)
        if not taxonomy:
            console.print("[red]Discovery produced no themes -- aborting before classification[/red]")
            raise typer.Exit(code=1)
        storage.save_taxonomy(taxonomy, run_dir / "taxonomy.json")
        console.print(f"[green]Discovered {len(taxonomy)} themes[/green] -> {run_dir / 'taxonomy.json'}")
        for t in taxonomy:
            console.print(f"  - {t.name}: {t.description}")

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
```

- [ ] **Step 4: Update the `report` command to auto-load taxonomy**

In `src/reddit_feedback/cli.py`, in `report_cmd` (lines 152-186), after the line `classifications = storage.load_classifications(classifications_path)` add:

```python
    taxonomy_path = run_dir / "taxonomy.json"
    taxonomy = storage.load_taxonomy(taxonomy_path) if taxonomy_path.exists() else None
```

Then update the two `report_mod` calls to pass it through:

```python
    report_mod.write_markdown_report(themes, metadata, md_path, topic=topic, taxonomy=taxonomy)
    report_mod.write_json_report(themes, metadata, json_path, taxonomy=taxonomy)
```

- [ ] **Step 5: Update the `run` command**

In `src/reddit_feedback/cli.py`, in the `run` command signature (lines 232-256), change `topic: str = typer.Option(..., "--topic", "-t", ...)` to `topic: Optional[str] = typer.Option(None, "--topic", "-t", ...)` and add, in the same parameter list:

```python
    discover: bool = typer.Option(
        False, "--discover", help="Discover a theme taxonomy from the data instead of using --topic"
    ),
    taxonomy_size: int = typer.Option(
        150, "--taxonomy-size", help="Number of items to sample for taxonomy discovery (only with --discover)"
    ),
```

At the top of the `run` command body, after `_setup_logging(verbose)` (line 258), add the same validation as `classify`:

```python
    if bool(topic) == discover:
        console.print("[red]Error:[/red] pass exactly one of --topic or --discover")
        raise typer.Exit(code=1)
```

Replace the classification block (lines 297-310) with:

```python
    classifications_path = out_dir / "classifications.jsonl"
    classifications_path.write_text("")
    results: list[Classification] = []

    def _on_batch(batch: list[Classification]) -> None:
        storage.append_classifications(batch, classifications_path)
        results.extend(batch)

    taxonomy = None
    if discover:
        console.print(f"[bold]Discovering taxonomy[/bold] (sampling up to {taxonomy_size} of {len(items)} items)")
        taxonomy = classifier_mod.discover_taxonomy(items, sample_size=taxonomy_size, model=model)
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
        console.print(f"[bold]Classifying against topic:[/bold] {topic!r}")
        classifier_mod.run_classification(
            items, topic=topic, model=model, batch_size=batch_size, on_batch=_on_batch
        )
    relevant = sum(1 for c in results if c.is_relevant)
    console.print(f"[green]Classified {len(results)} items[/green] ({relevant} relevant)")
```

Then update the final report-writing calls (lines 323-324) to pass `taxonomy=taxonomy`:

```python
    report_mod.write_markdown_report(themes, metadata, md_path, topic=topic, taxonomy=taxonomy)
    report_mod.write_json_report(themes, metadata, json_path, taxonomy=taxonomy)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: all PASS

- [ ] **Step 7: Run the full test suite**

Run: `pytest -q`
Expected: all tests PASS (this confirms the `pull`/`combine` commands and existing `classify`/`run`/`report` topic-mode paths are unaffected)

- [ ] **Step 8: Manual smoke test of `--discover` on real data (optional but recommended)**

If a prior `runs/whoop/<timestamp>/` directory with `raw_items.jsonl` exists locally:

```bash
reddit-feedback classify runs/whoop/<timestamp> --discover --taxonomy-size 50
reddit-feedback report runs/whoop/<timestamp> --subreddit whoop
```

Expected: console prints a discovered theme list, `taxonomy.json` appears in the run dir, and `report.md` opens with a "Discovered Taxonomy" section followed by ranked themes.

- [ ] **Step 9: Commit**

```bash
git add src/reddit_feedback/cli.py tests/test_cli.py
git commit -m "feat: wire --discover/--taxonomy-size into classify and run commands"
```

---

### Task 6: README update

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: nothing (documentation only)
- Produces: nothing consumed by other tasks

- [ ] **Step 1: Move broad taxonomy discovery from Roadmap to the pipeline description**

In `README.md`, replace this paragraph (currently lines 11-15):

```
Classification is **topic-scoped**: you tell it what you're looking for
(e.g. "sleep tracking features and battery life") and it judges each
post/comment's relevance and sub-theme against that topic, rather than
discovering an open-ended taxonomy across the whole subreddit. That
broader, taxonomy-discovery mode is on the roadmap below.
```

with:

```
Classification runs in one of two modes:
- **Topic-scoped** (`--topic`): you tell it what you're looking for (e.g.
  "sleep tracking features and battery life") and it judges each
  post/comment's relevance and sub-theme against that topic.
- **Broad discovery** (`--discover`): no topic needed. A first pass samples
  the pulled items and proposes a theme taxonomy directly from the
  subreddit's own discussion (saved as `taxonomy.json`); a second pass
  classifies every item against that taxonomy. Useful when you don't yet
  know what themes matter and want the data to tell you.
```

- [ ] **Step 2: Remove the now-built roadmap item**

In the `**Roadmap**:` section (currently lines 71-80), remove this bullet:

```
- Add a broad, un-scoped mode back: discover an evolving theme taxonomy
  across an entire subreddit run (no `--topic` needed) instead of judging
  relevance against one target topic — the original design this project
  started from, deferred in favor of shipping the topic-scoped path first.
```

leaving only the OAuth/PRAW roadmap bullet.

- [ ] **Step 3: Add a `--discover` usage example**

In the `## Usage` section, after the existing one-shot `run` example (after line 97), add:

```
Broad discovery mode (no `--topic`, taxonomy emerges from the data):

```bash
reddit-feedback run whoop --discover --window-days 90
```

`--taxonomy-size` (default 150) controls how many items the discovery
pass samples to propose the taxonomy; the full pull is still classified
against it in pass 2. Output includes `taxonomy.json` alongside the usual
`report.md`/`report.json`.
```

- [ ] **Step 4: Note the `combine` limitation**

In the `## Project layout` section or immediately after the Usage section (wherever reads most naturally given the final file), add a short note:

```
**Note:** `combine` merges classifications across runs by item id, but does
not reconcile taxonomies across separately-`--discover`ed runs -- if you
plan to `combine` multiple discovery runs, re-run `classify --discover`
against the merged `raw_items.jsonl` first so they share one taxonomy.
```

- [ ] **Step 5: Review rendered README**

Run: `cat README.md` and read through top-to-bottom to confirm no leftover references to the taxonomy mode as unbuilt, and that the new sections read naturally in place.

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: document --discover broad taxonomy mode"
```
