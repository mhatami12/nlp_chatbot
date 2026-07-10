import logging
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

from app.config import settings

logger = logging.getLogger(__name__)

_SKIPPED_LINK_SCHEMES = ("mailto:", "tel:", "javascript:")


@dataclass
class CrawlConfig:
    """Tunables for recursive site crawling."""

    max_depth: int = 2
    allowed_domains: list[str] = field(default_factory=lambda: ["uni-trier.de"])
    excluded_urls: list[str] = field(default_factory=list)
    max_pages: int = 200

    @classmethod
    def from_settings(cls) -> "CrawlConfig":
        return cls(
            max_depth=settings.crawl_max_depth,
            allowed_domains=list(settings.crawl_allowed_domains),
            excluded_urls=list(settings.crawl_excluded_urls),
            max_pages=settings.crawl_max_pages,
        )


def load_source_urls(path: Path) -> list[str]:
    """Reads the configured list of data source URLs from a YAML file."""
    if not path.exists():
        logger.warning("Data sources file not found: %s", path.resolve())
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    urls = data.get("sources") or []
    logger.info("Loaded %d configured source URL(s) from %s", len(urls), path.resolve())
    return urls


def _slugify(url: str) -> str:
    parsed = urlparse(url)
    slug = f"{parsed.netloc}{parsed.path}".strip("/").replace("/", "_")
    return slug or url


def _extract_text_from_html(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    lines = (line.strip() for line in soup.get_text(separator="\n").splitlines())
    return "\n".join(line for line in lines if line)


def _extract_text_from_pdf(content: bytes) -> str:
    import fitz  # PyMuPDF

    with fitz.open(stream=content, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc).strip()


def _fetch_url(url: str) -> requests.Response | None:
    """Performs the raw GET request for a URL. Returns None if it's unreachable."""
    try:
        response = requests.get(url, timeout=settings.web_fetch_timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None
    return response


def _parse_response(url: str, response: requests.Response) -> dict | None:
    """Extracts text content from an already-fetched response."""
    content_type = response.headers.get("content-type", "")
    is_pdf = "pdf" in content_type.lower() or url.lower().endswith(".pdf")
    try:
        if is_pdf:
            text = _extract_text_from_pdf(response.content)
        else:
            text = _extract_text_from_html(response.content)
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", url, exc)
        return None

    if not text:
        logger.warning("No text extracted from %s", url)
        return None

    logger.info("Fetched and parsed %s (%d chars)", url, len(text))
    return {"id": _slugify(url), "text": text, "source": url}


def _normalize_url(url: str) -> str:
    """Drops the fragment and trailing slash so equivalent URLs (anchors on the
    same page, or `/en` vs `/en/`) collapse to one visited-set entry instead of
    being fetched twice and colliding on the same slugified chunk id."""
    parsed = urlparse(url)._replace(fragment="")
    path = parsed.path.rstrip("/") or "/"
    return parsed._replace(path=path).geturl()


def _is_allowed_domain(url: str, allowed_domains: list[str]) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return any(host == domain or host.endswith(f".{domain}") for domain in allowed_domains)


def _is_excluded(url: str, excluded_urls: list[str]) -> bool:
    return any(pattern in url for pattern in excluded_urls)


def extract_links(html: bytes, base_url: str) -> list[str]:
    """Resolves every <a href> in a page to an absolute URL."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith("#") or href.startswith(_SKIPPED_LINK_SCHEMES):
            continue
        links.append(urljoin(base_url, href))
    return links


def crawl_web_documents(seed_urls: list[str], config: CrawlConfig | None = None) -> list[dict]:
    """Recursively crawls from the seed URLs, following internal links up to a max depth.

    Each URL is visited at most once. Only links on an allowed domain are
    followed; everything else (external sites, excluded URLs) is skipped
    without being fetched.
    """
    config = config or CrawlConfig.from_settings()
    visited: set[str] = set()
    documents: list[dict] = []
    frontier = list(dict.fromkeys(_normalize_url(url) for url in seed_urls))
    depth = 0

    while frontier:
        frontier = [
            url for url in frontier if url not in visited and not _is_excluded(url, config.excluded_urls)
        ]
        remaining_budget = config.max_pages - len(visited)
        if remaining_budget <= 0:
            logger.warning("Reached crawl max_pages limit (%d); stopping", config.max_pages)
            break
        if len(frontier) > remaining_budget:
            logger.warning(
                "Depth %d frontier (%d URLs) exceeds remaining max_pages budget (%d); trimming",
                depth,
                len(frontier),
                remaining_budget,
            )
            frontier = frontier[:remaining_budget]
        if not frontier:
            break

        visited.update(frontier)
        logger.info("Crawling depth %d: fetching %d URL(s)", depth, len(frontier))

        next_frontier: dict[str, None] = {}
        for url in frontier:
            response = _fetch_url(url)
            if response is None:
                continue

            doc = _parse_response(url, response)
            if doc is not None:
                documents.append(doc)

            content_type = response.headers.get("content-type", "")
            is_html = "html" in content_type.lower() and not url.lower().endswith(".pdf")
            if not is_html or depth >= config.max_depth:
                continue

            for link in extract_links(response.content, url):
                link = _normalize_url(link)
                if link not in visited and _is_allowed_domain(link, config.allowed_domains):
                    next_frontier.setdefault(link, None)

        frontier = list(next_frontier)
        depth += 1

    logger.info(
        "Crawl complete: visited %d URL(s), collected %d document(s)",
        len(visited),
        len(documents),
    )
    return documents
