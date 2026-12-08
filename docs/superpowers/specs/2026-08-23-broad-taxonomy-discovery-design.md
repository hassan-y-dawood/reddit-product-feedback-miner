# Broad Taxonomy Discovery — Design

Status: approved, ready for implementation plan
Date: 2026-08-23

## Problem

The classifier currently requires a `--topic` (e.g. "sleep tracking features
and battery life") and judges each item's relevance and sub-themes against
that one target. This is deliberate and works well when you already know
what you're looking for. But it can't answer the open-ended question: "what
are people in this subreddit complaining about / asking for, across
everything?" That's the original mode this project started from
(`README.md`'s roadmap), deferred in favor of shipping the topic-scoped path
first.

This spec adds that mode back as **broad taxonomy discovery**: no fixed
topic, themes emerge from the subreddit's own discussion.

## Goals

- Discover a theme taxonomy directly from a subreddit's pulled items, with
  no `--topic` input.
- Reuse the existing pipeline's data types, storage format, scoring, and
  report rendering as-is wherever possible — this is a new classification
  *input mode*, not a new pipeline.
- Keep the taxonomy auditable: it's a real artifact on disk, not just an
  implementation detail baked into prompts.
- Keep cost/latency predictable: one bounded discovery pass, not an
  open-ended or streaming taxonomy that keeps mutating.

## Non-goals (v1)

- Reconciling taxonomies across multiple independently-discovered runs in
  `combine`. Each `--discover` run invents its own taxonomy; `combine`
  merges classifications by item id as it does today, with no attempt to
  align differently-named-but-equivalent themes across runs. Documented as
  a known limitation, not built.
- Embeddings/clustering-based theme discovery. Two-pass LLM discovery only.
- Changing `pull`'s behavior. Discovery mode simply omits `--keyword`;
  `pull` already supports running with no keyword filters.

## Design

### Pipeline shape

Two-pass classification, gated by a new `--discover` boolean flag on
`classify` and `run`, mutually exclusive with `--topic`.

1. **Pass 1 — discovery.** Randomly sample `--taxonomy-size` items (default
   150, or all items if fewer) from the run's pulled items. Batch them
   through the `claude` CLI with a new discovery-mode system prompt asking
   the model to propose normalized theme labels + one-line descriptions
   covering the product feedback it sees in the sample — no target topic,
   just "what recurring themes are here." Merge/dedupe proposals across
   batches into one taxonomy of 15–30 themes, plus an implicit `"Other"`
   catch-all appended at the end. Save as `taxonomy.json` in the run
   directory.
2. **Pass 2 — classify.** Run the existing batched classification loop
   unchanged in structure, but with a discovery-mode prompt variant: the
   model classifies each item's relevance (any substantive product
   feedback, not "relevant to topic X"), sentiment, intensity, confidence,
   and paraphrase as before, but `themes` must be chosen from the fixed
   taxonomy (or `"Other"`) instead of invented freely. Output is still
   `Classification` objects, identical shape to topic-scoped mode — so
   `scoring.py` requires no changes at all.

### `models.py`

New frozen dataclass:

```python
@dataclass(frozen=True)
class Theme:
    name: str
    description: str
```

`taxonomy.json` is `list[Theme]` serialized, one file per run directory.

### `classifier.py`

- `_DISCOVERY_SYSTEM_PROMPT`: new system prompt for pass 1. Same
  JSON-array-response convention as classification, but each response
  object is `{name, description}` rather than a per-item classification.
- `discover_taxonomy(items: list[RawItem], sample_size: int = 150, model: str = _DEFAULT_MODEL) -> list[Theme]`:
  randomly samples up to `sample_size` items, batches the sample through the
  same batching mechanism as classification (same batch size), calls the
  discovery prompt per batch, merges/dedupes theme proposals by normalized
  name across batches, appends `Theme(name="Other", description="Doesn't
  fit any other discovered theme")` at the end.
- `_SYSTEM_PROMPT` gets a discovery-mode sibling (`_DISCOVERY_CLASSIFY_PROMPT`
  or similar) for pass 2: same output fields as today
  (`is_relevant, themes, sentiment, intensity, confidence, paraphrase`), but:
  - `is_relevant`: true if the item expresses an opinion, complaint,
    praise, or experience about the product/service in any respect; false
    for memes, off-topic chatter, unrelated discussion, or pure Q&A with no
    opinion expressed.
  - `themes`: must be chosen from the taxonomy list embedded in the prompt
    (given as `name: description` lines), using `"Other"` when nothing
    fits. Still 1-3 labels per item, per the existing field semantics.
- `classify_batch` and `run_classification` gain a `taxonomy: list[Theme] | None = None`
  parameter alongside the existing `topic: str | None`. Exactly one of the
  two is expected to be set by the caller (CLI enforces this — see below);
  whichever is set selects the prompt variant used to format the batch
  call. No other change to the batching/persistence loop.

### `storage.py`

- `save_taxonomy(taxonomy: list[Theme], path: Path) -> None` and
  `load_taxonomy(path: Path) -> list[Theme]`, following the existing
  JSON(L) read/write helper conventions already used for raw items and
  classifications.

### `cli.py`

- `classify` and `run`: `--topic` becomes `Optional[str]`. New
  `--discover` boolean flag and `--taxonomy-size` int option (default 150).
  Validation at the top of each command: exactly one of `--topic` /
  `--discover` must be given; otherwise print an error and
  `raise typer.Exit(code=1)` before any Reddit/LLM call, matching the
  existing `ConfigError`/`ClaudeCliNotFoundError` handling style.
- When `--discover` is set: call `classifier_mod.discover_taxonomy(...)`,
  print the discovered themes to console, `storage.save_taxonomy(...)` to
  `<run_dir>/taxonomy.json`, then call `run_classification(items, taxonomy=taxonomy, ...)`
  instead of passing `topic=`.
- `report` and `combine`: no new flag. If `<run_dir>/taxonomy.json` exists,
  load it and pass it through to `report_mod.write_markdown_report` /
  `write_json_report` for the legend. `--topic` stays optional/cosmetic as
  today (shown in the report header when given).
- `combine`: unchanged. Per Non-goals above, no taxonomy reconciliation
  across merged runs.

### `report.py`

- `write_markdown_report(..., taxonomy: list[Theme] | None = None)`: when
  given, renders a "Discovered Taxonomy" section (theme name + description,
  alphabetical) after the header and before the ranked-themes section.
- `write_json_report(..., taxonomy: list[Theme] | None = None)`: includes a
  top-level `"taxonomy"` array (list of `{name, description}`) when given.

### Error handling

- Pass 1 discovery batches reuse the existing per-batch
  try/except-and-skip pattern already in `run_classification` — a failed
  discovery batch just contributes fewer theme proposals, not an aborted
  run.
- If `discover_taxonomy` yields zero themes (e.g. `claude` CLI unavailable,
  empty/too-small sample), fail fast with a clear console error before
  pass 2 runs — mirrors the style of `ensure_claude_cli_available()`.
- `--topic`/`--discover` both given or neither given: CLI validation error,
  exit code 1, before any network or LLM call.

### Testing

- `test_classifier.py`: `discover_taxonomy` with a mocked `claude` CLI —
  parses proposals into `Theme` objects, dedupes across batches by
  normalized name, always appends `"Other"`. Discovery-mode `classify_batch`
  — prompt includes the taxonomy, returned themes are constrained to
  taxonomy names.
- `test_storage.py`: `save_taxonomy`/`load_taxonomy` round-trip.
- `test_report.py`: markdown/JSON output includes the taxonomy legend
  section when `taxonomy` is passed, omits it when not.
- `test_cli.py` (new, if not already present): `--topic`/`--discover`
  mutual-exclusivity validation on `classify` and `run`.

## Open items for the implementation plan

None — all design decisions were made during brainstorming (see approvals
above). The implementation plan should sequence: `models.py` → `storage.py`
→ `classifier.py` (with unit tests) → `cli.py` wiring → `report.py` → CLI
integration tests → README update (move this item from Roadmap to the
feature list).
