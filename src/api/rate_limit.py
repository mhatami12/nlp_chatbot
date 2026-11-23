import logging
import re
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from src.config import settings

logger = logging.getLogger(__name__)

RATE_LIMIT_DETAIL = "Too many questions in a short time. Please wait a minute and try again."


class RateLimiter:
    """At most `limit` calls per `window_s` seconds for each key (an IP address), in memory.
    Every answer uses the shared vLLM GPU, so one client sending questions in a loop would slow
    the chatbot down for everyone. One uvicorn worker keeps one count; with several workers
    each counts on its own."""

    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            calls = self._calls.setdefault(key, deque())
            while calls and calls[0] <= now - self.window_s:
                calls.popleft()
            if len(calls) >= limit:
                return False
            calls.append(now)
            if len(self._calls) > 10_000:
                # forget addresses that have not asked anything within the window
                self._calls = {k: v for k, v in self._calls.items() if v and v[-1] > now - self.window_s}
            return True

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


limiter = RateLimiter()

CLIENT_ID_HEADER = "X-Client-ID"
# the browser's random id (rag-chat-ui: clientId.js); anything else counts as "no id"
_VALID_CLIENT_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def limit_questions(request: Request) -> None:
    """FastAPI dependency for /api/ask, two limits per minute (0 = no limit):

    - settings.rate_limit_per_minute for one browser: the IP address plus the random id the web
      UI keeps in the browser (X-Client-ID). In a seminar many people share one IP address
      (eduroam, one router), and each of them gets the full limit.
    - settings.rate_limit_per_ip_per_minute for the IP address as a whole, so a script cannot
      get around the first limit by sending a new id with every question.
    """
    client = request.client.host if request.client else "unknown"
    client_id = request.headers.get(CLIENT_ID_HEADER, "")
    browser = f"{client}|{client_id}" if _VALID_CLIENT_ID.match(client_id) else client

    ip_limit = settings.rate_limit_per_ip_per_minute
    if ip_limit > 0 and not limiter.allow(f"ip:{client}", ip_limit):
        logger.warning("Rate limit: %s sent more than %d questions within a minute", client, ip_limit)
        raise HTTPException(status_code=429, detail=RATE_LIMIT_DETAIL)

    limit = settings.rate_limit_per_minute
    if limit > 0 and not limiter.allow(f"browser:{browser}", limit):
        logger.warning("Rate limit: browser %s sent more than %d questions within a minute", browser, limit)
        raise HTTPException(status_code=429, detail=RATE_LIMIT_DETAIL)
