"""Pulls posts and comments from a subreddit via Reddit's JSON endpoints.

Reddit blocks anonymous requests to these endpoints outright as of this
writing, so we authenticate as a logged-in browser session (a `Cookie`
header copied from the user's own browser -- see RedditConfig) rather than
via OAuth app credentials, which are currently gated behind an approval
request (see README roadmap). Reddit doesn't publish a hard rate limit for
these requests either way, so we self-throttle conservatively (see
`_REQUEST_INTERVAL_SECONDS`) and back off with retries on 429.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from .config import RedditConfig
from .models import ItemType, RawItem

logger = logging.getLogger(__name__)

BASE_URL = "https://www.reddit.com"
_REQUEST_INTERVAL_SECONDS = 3.0
_MAX_RETRIES = 7
_LISTING_PAGE_SIZE = 100

# Reddit's search `t` (time_filter) param only accepts these buckets -- pick
# the smallest one that still covers the requested window.
_TIME_FILTER_BREAKPOINTS = [
    (1, "day"),
    (7, "week"),
    (31, "month"),
    (365, "year"),
]


def _time_filter_for_window(window_days: int) -> str:
    for max_days, label in _TIME_FILTER_BREAKPOINTS:
        if window_days <= max_days:
            return label
    return "all"


def _matches_keywords(text: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in keywords)


class RedditSession:
    """Thin `requests` wrapper: sets a descriptive User-Agent, self-throttles
    between calls, and retries with backoff on 429."""

    def __init__(self, user_agent: str, cookie: str):
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Cookie": cookie})
        self._last_request_at = 0.0

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            self._throttle()
            try:
                resp = self._session.get(url, params=params, timeout=15)
            except requests.RequestException as e:
                last_error = e
                logger.warning("Request failed (%s), retrying", e)
                continue
            if resp.status_code == 403:
                raise RuntimeError(
                    f"Reddit returned 403 for {url}. Your REDDIT_COOKIE has likely "
                    "expired or is invalid -- re-copy the Cookie header from your "
                    "browser (must be logged into reddit.com) and update .env."
                )
            if resp.status_code == 429:
                wait = min(60.0, (2**attempt) * 2)
                logger.warning("Rate limited on %s, backing off %.0fs", url, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Exceeded retries fetching {url}") from last_error

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < _REQUEST_INTERVAL_SECONDS:
            time.sleep(_REQUEST_INTERVAL_SECONDS - elapsed)
        self._last_request_at = time.monotonic()


def build_reddit_session(config: RedditConfig) -> RedditSession:
    return RedditSession(user_agent=config.user_agent, cookie=config.cookie)


def _post_data_to_raw_item(data: dict) -> RawItem:
    text_parts = [data.get("title") or ""]
    if data.get("selftext"):
        text_parts.append(data["selftext"])
    return RawItem(
        id=data["id"],
        type=ItemType.POST,
        subreddit=data.get("subreddit", ""),
        author=data.get("author") or "[deleted]",
        text="\n\n".join(p for p in text_parts if p),
        score=data.get("score", 0),
        created_utc=datetime.fromtimestamp(data["created_utc"], tz=timezone.utc),
        permalink=f"{BASE_URL}{data.get('permalink', '')}",
        parent_id=None,
        is_top_level=True,
    )


def _comment_data_to_raw_item(data: dict) -> RawItem | None:
    # Deleted/removed comments (and "more" stubs that slip through) have no body.
    if not data.get("body"):
        return None
    parent_id_full = data.get("parent_id") or ""
    is_top_level = parent_id_full.startswith("t3_")
    return RawItem(
        id=data["id"],
        type=ItemType.COMMENT,
        subreddit=data.get("subreddit", ""),
        author=data.get("author") or "[deleted]",
        text=data["body"],
        score=data.get("score", 0),
        created_utc=datetime.fromtimestamp(data["created_utc"], tz=timezone.utc),
        permalink=f"{BASE_URL}{data.get('permalink', '')}",
        parent_id=parent_id_full.split("_", 1)[-1] if parent_id_full else None,
        is_top_level=is_top_level,
    )


def fetch_submissions(
    session: RedditSession,
    subreddit_name: str,
    window_days: int,
    keyword_filters: list[str] | None = None,
    limit: int | None = None,
    exclude_ids: set[str] | None = None,
) -> Iterator[dict]:
    """Yield raw post `data` dicts from the subreddit within the time window.

    Uses the search endpoint when keywords are given (Reddit indexes post
    text server-side, far cheaper than pulling everything and filtering
    client side); otherwise walks `/new.json` newest-first, paginating via
    the `after` cursor and stopping as soon as a post crosses the window
    boundary.

    Posts in `exclude_ids` are skipped (not yielded, not counted toward
    `limit`) but pagination keeps advancing past them -- this is what lets a
    follow-up pull fetch the *next* N posts instead of re-fetching ones
    already pulled in an earlier run.
    """
    keyword_filters = keyword_filters or []
    exclude_ids = exclude_ids or set()
    cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
    time_filter = _time_filter_for_window(window_days)

    if keyword_filters:
        url = f"{BASE_URL}/r/{subreddit_name}/search.json"
        query = " OR ".join(keyword_filters)
        base_params: dict[str, Any] = {
            "q": query,
            "restrict_sr": "1",
            "sort": "new",
            "t": time_filter,
            "limit": _LISTING_PAGE_SIZE,
        }
        logger.info("Searching r/%s for %r (t=%s)", subreddit_name, query, time_filter)
    else:
        url = f"{BASE_URL}/r/{subreddit_name}/new.json"
        base_params = {"limit": _LISTING_PAGE_SIZE}
        logger.info("Walking r/%s new listing back to %s", subreddit_name, cutoff.date())

    after: str | None = None
    fetched = 0
    while True:
        params = dict(base_params)
        if after:
            params["after"] = after
        payload = session.get_json(url, params=params)
        children = payload.get("data", {}).get("children", [])
        if not children:
            break

        for child in children:
            data = child["data"]
            created = datetime.fromtimestamp(data["created_utc"], tz=timezone.utc)
            if created < cutoff:
                logger.info("Pulled %d submissions within window", fetched)
                return
            if data["id"] in exclude_ids:
                continue
            yield data
            fetched += 1
            if limit is not None and fetched >= limit:
                logger.info("Pulled %d submissions (post_limit reached)", fetched)
                return

        after = payload.get("data", {}).get("after")
        if not after:
            break

    logger.info("Pulled %d submissions within window", fetched)


def _flatten_comment_tree(children: list[dict]) -> Iterator[dict]:
    for child in children:
        if child.get("kind") != "t1":
            # Skip "more" stubs -- expanding them costs an extra request per
            # stub, not worth it for theme mining at this scale (mirrors the
            # replace_more(limit=0) tradeoff from the old PRAW-based client).
            continue
        data = child["data"]
        yield data
        replies = data.get("replies")
        if isinstance(replies, dict):
            yield from _flatten_comment_tree(replies.get("data", {}).get("children", []))


def fetch_comments(session: RedditSession, subreddit_name: str, post_id: str) -> Iterator[dict]:
    """Yield every comment `data` dict on a post, flattening the reply tree."""
    url = f"{BASE_URL}/r/{subreddit_name}/comments/{post_id}.json"
    payload = session.get_json(url, params={"limit": 500, "depth": 10})
    if not isinstance(payload, list) or len(payload) < 2:
        return
    comment_listing = payload[1]
    children = comment_listing.get("data", {}).get("children", [])
    yield from _flatten_comment_tree(children)


def pull_subreddit(
    config: RedditConfig,
    subreddit_name: str,
    window_days: int = 365,
    keyword_filters: list[str] | None = None,
    post_limit: int | None = None,
    exclude_post_ids: set[str] | None = None,
    on_item: Callable[[RawItem], None] | None = None,
) -> list[RawItem]:
    """Pull posts + all their comments from a subreddit, as flat RawItems.

    Keyword filters apply to the post search query AND are used to keep only
    comments that mention at least one keyword, when filters are given, so
    a keyword-filtered run doesn't pull in every comment on a tangentially
    matching thread.

    `exclude_post_ids` skips posts already pulled in a prior run (see
    storage.load_seen_post_ids) so a follow-up pull fetches the next batch
    instead of repeating the same ones.

    If `on_item` is given, it's called with each item as it's fetched (used
    by the CLI to persist incrementally), so a failure partway through
    (e.g. a listing request that exhausts its retries) doesn't lose
    everything pulled up to that point -- only fetch_comments failures for a
    single post are caught here; the caller is responsible for persisting
    what `on_item` has already seen if pull_subreddit itself raises.
    """
    keyword_filters = keyword_filters or []
    session = build_reddit_session(config)
    items: list[RawItem] = []

    for post_data in fetch_submissions(
        session,
        subreddit_name,
        window_days,
        keyword_filters,
        limit=post_limit,
        exclude_ids=exclude_post_ids,
    ):
        post_item = _post_data_to_raw_item(post_data)
        items.append(post_item)
        if on_item:
            on_item(post_item)

        try:
            comments = list(fetch_comments(session, subreddit_name, post_data["id"]))
        except Exception:
            # One thread's comments failing (e.g. persistent 429s) shouldn't
            # cost the whole pull -- the post itself is already captured.
            logger.exception("Failed to fetch comments for post %s, skipping its comments", post_data["id"])
            continue

        for comment_data in comments:
            raw = _comment_data_to_raw_item(comment_data)
            if raw is None:
                continue
            if keyword_filters and not _matches_keywords(raw.text, keyword_filters):
                continue
            items.append(raw)
            if on_item:
                on_item(raw)

    logger.info("Pulled %d total items from r/%s", len(items), subreddit_name)
    return items
