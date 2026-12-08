"""Environment-based configuration.

All secrets and run defaults come from environment variables (loaded from a
.env file in the working directory if present) so nothing sensitive ever
needs to be passed on the command line or hardcoded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration is missing."""


@dataclass(frozen=True)
class RedditConfig:
    """Reddit now blocks anonymous requests to its public JSON endpoints
    outright ("log in to your Reddit account or use your developer token"),
    so until REDDIT_CLIENT_ID/SECRET-based OAuth access is approved (see
    roadmap in README), we authenticate as a logged-in browser session
    instead: copy the `Cookie` request header from your own browser (already
    logged into Reddit) and set it as REDDIT_COOKIE. No password ever passes
    through this code.
    """

    user_agent: str
    cookie: str

    @classmethod
    def from_env(cls) -> "RedditConfig":
        user_agent = os.environ.get("REDDIT_USER_AGENT", "")
        if not user_agent:
            raise ConfigError(
                "Missing required env var: REDDIT_USER_AGENT. "
                "Copy .env.example to .env and fill it in with a descriptive "
                "User-Agent, e.g. 'reddit-feedback-miner/0.1 by u/your_username'."
            )
        cookie = os.environ.get("REDDIT_COOKIE", "")
        if not cookie:
            raise ConfigError(
                "Missing required env var: REDDIT_COOKIE. Reddit blocks "
                "anonymous requests to its JSON endpoints -- copy the "
                "'Cookie' request header from your browser while logged "
                "into reddit.com (DevTools -> Network -> any reddit.com "
                "request -> Request Headers -> Cookie) into .env. "
                "See README for the exact steps."
            )
        return cls(user_agent=user_agent, cookie=cookie)
