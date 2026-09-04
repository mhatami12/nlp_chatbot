import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

from src.config import settings

logger = logging.getLogger(__name__)

_SKIPPED_LINK_SCHEMES = ("mailto:", "tel:", "javascript:")

# Anchor text that carries no meaning on its own once the href is stripped out during
# plain-text extraction (e.g. "Weitere Infos finden Sie hier." -> "...hier." with the
# destination gone). Left unresolved, generation models have been observed to invent a
# fake placeholder URL to fill the gap. Match by the ENTIRE stripped anchor text so
# descriptive link text like "Admissions Office" or "PORTA" is left untouched.
_GENERIC_LINK_TEXT_PATTERN = re.compile(
    r"^(here|click here|hier|mehr|mehr erfahren|more|more info(rmation)?|"
    r"weitere info(s|rmationen)?|details?|link)$",
    re.IGNORECASE,
)

# Category mapping: URL patterns to categories
CATEGORY_PATTERNS = {
    "admission": r"(application|admission|enroll|apply)",
    "programs": r"(programs?|studies?|master|bachelor|degree)",
    "requirements": r"(requirement|prerequisite|english|language|proficiency)",
    "tuition": r"(tuition|fees?|cost|payment|financial)",
    "campus_life": r"(campus|accommodation|housing|student|dormitor)",
    "research": r"(research|project|thesis|dissertation)",
    "contact": r"(contact|faq|support|help|question)",
}


@dataclass(frozen=True)
class SourceConfig:
    url: str
    category: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class CrawlTarget:
    url: str
    category_hint: str | None = None
    seed_url: str | None = None


@dataclass
class CrawlConfig:
    """Tunables for recursive site crawling."""

    max_depth: int = 2
    allowed_domains: list[str] = field(default_factory=lambda: ["uni-trier.de"])
    excluded_urls: list[str] = field(default_factory=list)
    max_pages: int = 200
    enable_nested_links: bool = True
    enable_categorization: bool = True

    @classmethod
    def from_settings(cls) -> "CrawlConfig":
        return cls(
            max_depth=settings.crawl_max_depth,
            allowed_domains=list(settings.crawl_allowed_domains),
            excluded_urls=list(settings.crawl_excluded_urls),
            max_pages=settings.crawl_max_pages,
            enable_nested_links=True,
            enable_categorization=True,
        )


def load_source_urls(path: Path) -> list[SourceConfig]:
    """Reads the configured list of data source URLs from a YAML file.

    Supports either plain URL strings or mapping entries like:
    - url: https://example.com
      category: admission
      label: Admissions
    """
    if not path.exists():
        logger.warning("Data sources file not found: %s", path.resolve())
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = data.get("sources") or []
    sources: list[SourceConfig] = []
    for entry in entries:
        if isinstance(entry, str):
            sources.append(SourceConfig(url=entry))
            continue
        if isinstance(entry, dict) and entry.get("url"):
            sources.append(
                SourceConfig(
                    url=entry["url"],
                    category=entry.get("category"),
                    label=entry.get("label"),
                )
            )
    logger.info("Loaded %d configured source URL(s) from %s", len(sources), path.resolve())
    return sources


def _slugify(url: str) -> str:
    parsed = urlparse(url)
    slug = f"{parsed.netloc}{parsed.path}".strip("/").replace("/", "_")
    return slug or url


def _extract_text_from_html(content: bytes, base_url: str) -> str:
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    for anchor in soup.find_all("a", href=True):
        link_text = anchor.get_text(strip=True)
        if not _GENERIC_LINK_TEXT_PATTERN.match(link_text):
            continue
        href = anchor["href"].strip()
        if not href or href.startswith("#") or href.startswith(_SKIPPED_LINK_SCHEMES):
            continue
        absolute_url = urljoin(base_url, href)
        anchor.clear()
        anchor.append(f"{link_text} ({absolute_url})")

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


def _parse_response(
    target: CrawlTarget,
    response: requests.Response,
) -> dict | None:
    """Extracts text content from an already-fetched response."""
    url = target.url
    content_type = response.headers.get("content-type", "")
    is_pdf = "pdf" in content_type.lower() or url.lower().endswith(".pdf")
    try:
        if is_pdf:
            text = _extract_text_from_pdf(response.content)
        else:
            text = _extract_text_from_html(response.content, url)
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", url, exc)
        return None

    if not text:
        logger.warning("No text extracted from %s", url)
        return None

    logger.info("Fetched and parsed %s (%d chars)", url, len(text))

    category = _detect_category(url, text, target.category_hint)
    
    return {
        "id": _slugify(url),
        "text": text,
        "source": url,
        "category": category,
        "url": url,
        "seed_url": target.seed_url or url,
    }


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


def _score_category_matches(text: str) -> dict[str, int]:
    scores: dict[str, int] = {category: 0 for category in CATEGORY_PATTERNS}
    for category, pattern in CATEGORY_PATTERNS.items():
        scores[category] = len(re.findall(pattern, text, flags=re.IGNORECASE))
    return scores


def _detect_category(url: str, content: str = "", category_hint: str | None = None) -> str:
    """Detects document category from URL and content.
    
    Returns the category name (e.g., 'admission', 'programs') or 'general' if no match found.
    """
    combined_scores = _score_category_matches(url)
    if content:
        content_scores = _score_category_matches(content[:1200])
        for category, score in content_scores.items():
            combined_scores[category] += score * 2

    if category_hint in combined_scores:
        combined_scores[category_hint] += 2

    best_category = max(combined_scores, key=combined_scores.get)
    if combined_scores[best_category] <= 0:
        return category_hint or "general"

    logger.debug("Detected category '%s' for %s with score %s", best_category, url, combined_scores[best_category])
    return best_category


def _extract_nested_links_from_text(content: str, base_url: str) -> list[str]:
    """Extracts URLs embedded in text content (URLs not in HTML tags).
    
    This catches links that might be mentioned in text or hidden in content.
    """
    # Match common URL patterns in text
    url_pattern = r'https?://[^\s<>"\)]*'
    text_urls = re.findall(url_pattern, content)
    
    # Convert to absolute URLs
    links = []
    for url in text_urls:
        try:
            absolute_url = urljoin(base_url, url.strip(".,;:"))
            links.append(absolute_url)
        except Exception:
            continue
    
    return links


def extract_links(html: bytes, base_url: str, include_text_links: bool = True) -> list[str]:
    """Resolves every <a href> in a page to an absolute URL.
    
    Also optionally extracts links from text content if include_text_links is True.
    """
    soup = BeautifulSoup(html, "html.parser")
    links = []
    
    # Extract HTML links
    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith("#") or href.startswith(_SKIPPED_LINK_SCHEMES):
            continue
        links.append(urljoin(base_url, href))
    
    # Optionally extract links from text content
    if include_text_links:
        text = soup.get_text()
        text_links = _extract_nested_links_from_text(text, base_url)
        links.extend(text_links)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_links = []
    for link in links:
        if link not in seen:
            seen.add(link)
            unique_links.append(link)
    
    return unique_links


def crawl_web_documents(seed_urls: list[str | SourceConfig], config: CrawlConfig | None = None) -> list[dict]:
    """Recursively crawls from the seed URLs, following internal links up to a max depth.

    Each URL is visited at most once. Only links on an allowed domain are
    followed; everything else (external sites, excluded URLs) is skipped
    without being fetched.
    
    Also extracts category information and nested links from content.
    """
    config = config or CrawlConfig.from_settings()
    visited: set[str] = set()
    documents: list[dict] = []
    frontier: list[CrawlTarget] = []
    for seed in seed_urls:
        source = seed if isinstance(seed, SourceConfig) else SourceConfig(url=seed)
        frontier.append(
            CrawlTarget(
                url=_normalize_url(source.url),
                category_hint=source.category,
                seed_url=source.url,
            )
        )

    deduped_frontier: list[CrawlTarget] = []
    seen_frontier: set[str] = set()
    for target in frontier:
        if target.url in seen_frontier:
            continue
        seen_frontier.add(target.url)
        deduped_frontier.append(target)
    frontier = deduped_frontier
    depth = 0

    while frontier:
        frontier = [
            target for target in frontier if target.url not in visited and not _is_excluded(target.url, config.excluded_urls)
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

        visited.update(target.url for target in frontier)
        logger.info("Crawling depth %d: fetching %d URL(s)", depth, len(frontier))

        next_frontier: dict[str, CrawlTarget] = {}
        for target in frontier:
            response = _fetch_url(target.url)
            if response is None:
                continue

            doc = _parse_response(target, response)
            if doc is not None:
                documents.append(doc)
                logger.info("Document added: %s [category: %s]", doc["source"], doc.get("category", "unknown"))

            content_type = response.headers.get("content-type", "")
            is_html = "html" in content_type.lower() and not target.url.lower().endswith(".pdf")
            if not is_html or depth >= config.max_depth:
                continue

            # Extract links with nested link support
            links = extract_links(response.content, target.url, include_text_links=config.enable_nested_links)
            
            for link in links:
                link = _normalize_url(link)
                if link not in visited and _is_allowed_domain(link, config.allowed_domains):
                    # Only the explicitly configured seeds (data_sources.yaml) carry a
                    # trustworthy category. Pages discovered by following links inherit
                    # nothing: letting a hint cascade through the crawl is how an
                    # unrelated department's page (near-zero category signal of its own)
                    # ended up mislabeled "admission" and passed the retrieval filter -
                    # see fachbereich-v/zfje. Their category must come from their own
                    # URL/content, defaulting to "general" absent any real signal.
                    next_frontier.setdefault(
                        link,
                        CrawlTarget(
                            url=link,
                            category_hint=None,
                            seed_url=target.seed_url or target.url,
                        ),
                    )

        frontier = list(next_frontier.values())
        depth += 1

    logger.info(
        "Crawl complete: visited %d URL(s), collected %d document(s)",
        len(visited),
        len(documents),
    )
    
    # Log category distribution
    if config.enable_categorization:
        category_counts = {}
        for doc in documents:
            cat = doc.get("category", "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1
        logger.info("Category distribution: %s", category_counts)
    
    return documents
