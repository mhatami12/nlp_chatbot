import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from src.config import settings

logger = logging.getLogger(__name__)

# only "this page does not exist": a timeout or another error keeps the link, so that a slow
# university server does not hide a working one
_GONE = {404, 410}
# some servers refuse HEAD; the link is then checked with GET
_HEAD_REFUSED = {403, 405, 501}

_cache: dict[str, tuple[bool, float]] = {}
_lock = threading.Lock()


def is_gone(url: str) -> bool:
    now = time.monotonic()
    with _lock:
        cached = _cache.get(url)
    if cached and now - cached[1] < settings.link_check_cache_hours * 3600:
        return cached[0]
    timeout = settings.link_check_timeout_s
    try:
        response = requests.head(url, timeout=timeout, allow_redirects=True)
        if response.status_code in _HEAD_REFUSED:
            response = requests.get(url, timeout=timeout, allow_redirects=True, stream=True)
            response.close()
    except requests.RequestException as exc:
        logger.info("Link check failed, the link is kept: %s (%s)", url, type(exc).__name__)
        return False
    gone = response.status_code in _GONE
    with _lock:
        _cache[url] = (gone, now)
    return gone


def gone_links(urls: list[str]) -> set[str]:
    urls = list(dict.fromkeys(urls))
    if not urls or not settings.check_source_links:
        return set()
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        results = list(pool.map(is_gone, urls))
    return {url for url, gone in zip(urls, results) if gone}


def reset_cache() -> None:
    with _lock:
        _cache.clear()
