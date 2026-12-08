# reddit-product-feedback-miner

Mine and rank recurring product feedback themes from any subreddit. Point it
at `r/ouraring`, `r/whoop`, or any product's subreddit and get back a ranked
list of pain points, feature requests, and UX complaints — mined from
qualitative discussion that's normally too high-volume for a product team to
read manually.

Pipeline: **Pull → Classify → Aggregate → Report**

Classification runs in one of two modes:
- **Topic-scoped** (`--topic`): you tell it what you're looking for (e.g.
  "sleep tracking features and battery life") and it judges each
  post/comment's relevance and sub-theme against that topic.
- **Broad discovery** (`--discover`): no topic needed. A first pass samples
  the pulled items and proposes a theme taxonomy directly from the
  subreddit's own discussion (saved as `taxonomy.json`); a second pass
  classifies every item against that taxonomy. Useful when you don't yet
  know what themes matter and want the data to tell you.

1. **Pull**: fetch posts + comments from a subreddit within a time window,
   via Reddit's JSON endpoints, authenticated as a logged-in browser session
   (see Setup — cookie-based, no API app approval needed).
2. **Classify** (see [`classifier.py`](src/reddit_feedback/classifier.py)):
   batch items through the local `claude` CLI (Claude Code) to determine
   relevance to your `--topic`, extract normalized sub-theme labels within
   it, and score sentiment/intensity. Runs on your existing Claude
   subscription (Pro/Max) — no separate Anthropic API key needed.
3. **Aggregate** (see [`scoring.py`](src/reddit_feedback/scoring.py)):
   group classified items by theme and compute a composite score from
   frequency, unique voices, upvotes, recency, and sentiment intensity.
4. **Report** (see [`report.py`](src/reddit_feedback/report.py)): render a
   ranked markdown/JSON report with paraphrased example quotes (never
   verbatim — see Copyright note below) and representative thread links.

Every stage's output is persisted as JSONL under `runs/<subreddit>/<timestamp>/`,
so classification never needs to re-pull Reddit and aggregation never needs
to re-call the LLM — each stage is independently rerunnable and auditable.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/hassan-y-dawood/reddit-product-feedback-miner.git
cd reddit-product-feedback-miner
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and fill in:

- `REDDIT_COOKIE` — Reddit blocks anonymous requests to its JSON endpoints
  outright ("log in to your Reddit account or use your developer token"), so
  we authenticate as a logged-in browser session instead:
  1. Log into reddit.com in your browser.
  2. Open DevTools → Network tab, reload the page.
  3. Click any request to reddit.com → Request Headers.
  4. Copy the entire `Cookie` header value.
  5. Paste it in as `REDDIT_COOKIE`. Your password never passes through this
     repo — only the resulting session cookie, which you control and can
     revoke any time by logging out.

  This cookie will expire/rotate eventually — if pulls start failing with a
  403, re-copy it.
- `REDDIT_USER_AGENT` — a descriptive, unique User-Agent (e.g.
  `reddit-feedback-miner/0.1 by u/your_username`); Reddit blocks
  generic/missing ones.

No Anthropic API key needed. `classify` and `run` shell out to the local
`claude` CLI, so they use whatever Claude subscription you're already logged
into via Claude Code (install/login: https://claude.com/claude-code). Each
classification batch runs with tools disabled and a minimal system prompt
override to keep per-call overhead small.

**Roadmap**:
- Swap cookie-based Reddit auth for a proper OAuth app
  (`REDDIT_CLIENT_ID`/`REDDIT_CLIENT_SECRET`, via PRAW) once Reddit's Data
  API access request is approved — the self-serve app creation flow is
  currently gated behind an approval process. `reddit_client.py` is the only
  module that would need to change; everything downstream is unaffected.

## Usage

One-shot, full pipeline:

```bash
reddit-feedback run whoop \
  --topic "sleep tracking features and battery life" \
  --keyword sleep --keyword battery --keyword "sleep score" --keyword REM --keyword charge \
  --window-days 365
```

`--keyword` narrows the Reddit-side pull (cheap, server-side); `--topic` is
what the LLM judges relevance and sub-themes against during classification.
Passing a handful of keywords related to your topic keeps the pull focused
without limiting the classifier to literal keyword matches. Output lands in
`runs/whoop/<timestamp>/report.md` (+ `report.json`).

Broad discovery mode (no `--topic`, taxonomy emerges from the data):

```bash
reddit-feedback run whoop --discover --window-days 90
```

`--taxonomy-size` (default 150) controls how many items the discovery
pass samples to propose the taxonomy; the full pull is still classified
against it in pass 2. Output includes `taxonomy.json` alongside the usual
`report.md`/`report.json`.

Or run each stage separately — useful for reclassifying an existing pull
against a different topic, or re-scoring/reporting without re-calling the LLM:

```bash
reddit-feedback pull whoop --window-days 365 --keyword sleep --keyword battery
reddit-feedback classify runs/whoop/<timestamp> --topic "sleep tracking features and battery life"
reddit-feedback report runs/whoop/<timestamp> --subreddit whoop --window-days 365 --topic "sleep tracking features and battery life"
```

**Note:** `combine` merges classifications across runs by item id, but does
not reconcile taxonomies across separately-`--discover`ed runs -- if you
plan to `combine` multiple discovery runs, re-run `classify --discover`
against the merged `raw_items.jsonl` first so they share one taxonomy.

## Development

```bash
pytest -q
```

## Project layout

```
src/reddit_feedback/
  config.py          env-based config (Reddit User-Agent + cookie)
  models.py          shared dataclasses: RawItem, Classification, ThemeScore, RunMetadata
  reddit_client.py   pull of posts + comments via Reddit's public JSON endpoints
  storage.py         JSONL persistence per pipeline stage
  classifier.py      LLM batch classification via `claude` CLI, scoped to a --topic
  scoring.py         composite scoring + ranking
  report.py          markdown/JSON report rendering
  cli.py             typer CLI entrypoint: pull / classify / report / run
tests/
```

## Copyright note

Report output includes paraphrased summaries of what people said, generated
by the classifier — never verbatim quotes — plus links to the original
threads for full context. This is intentional: mined public discussion,
presented as a synthesized signal, not scraped/republished text.

## License

MIT
