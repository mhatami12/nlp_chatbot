import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml
from bs4 import BeautifulSoup

from src.ingestion.structured_html import applies_to as _structured_html_applies

from src.config import settings

logger = logging.getLogger(__name__)

CP_LINE = re.compile(r"^\d+ CP$")      # label of a box, e.g. "10 CP"
LEGEND_WORD = re.compile(r"^\(\d+$")   # legend entries look like "(45 CP)"
LINE_TOL = 3                           # points: words closer than this vertically = same line


def _group_lines(words):
    """Group words into lines, top-to-bottom, each line left-to-right."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < LINE_TOL:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [" ".join(x["text"] for x in sorted(l, key=lambda w: w["x0"])) for l in lines]


def extract_grid_page(page):
    """Column-aware text for a semester-grid page, or None if the page isn't one."""
    # 1. Column boundaries = the thin vertical divider lines (drawn as rects).
    dividers = sorted((r["x0"] + r["x1"]) / 2 for r in page.rects
                      if r["width"] < 1.5 and r["height"] > 50)
    if not dividers:
        return None
    n_cols = len(dividers) + 1

    def col_of(w):
        return sum((w["x0"] + w["x1"]) / 2 > d for d in dividers)

    words = page.extract_words()

    # 2. Header row: exactly one single-digit semester number per column, on one line.
    digits = [w for w in words if len(w["text"]) == 1 and w["text"].isdigit()]
    header = None
    for d in digits:
        row = [w for w in digits if abs(w["top"] - d["top"]) < LINE_TOL]
        if len(row) == n_cols and sorted(col_of(w) for w in row) == list(range(n_cols)):
            header = sorted(row, key=col_of)
            break
    if header is None:
        return None
    grid_top = min(w["top"] for w in header)
    header_ids = {id(w) for w in header}

    # 3. Legend starts at the first "(45 CP)"-style word below the header.
    legend_tops = [w["top"] for w in words if LEGEND_WORD.match(w["text"]) and w["top"] > grid_top]
    legend_top = min(legend_tops) - LINE_TOL if legend_tops else page.height + 1

    preamble = [w for w in words if w["top"] < grid_top - LINE_TOL]
    legend = [w for w in words if w["top"] >= legend_top]
    body = [w for w in words
            if grid_top - LINE_TOL <= w["top"] < legend_top and id(w) not in header_ids]

    # "M" marker above a column = mobility window for that semester.
    m_marks = [w for w in preamble if w["text"] == "M"]
    preamble = [w for w in preamble if w["text"] != "M"]
    mobility = [f"Mobility window (M): Semester {header[col_of(m)]['text']}" for m in m_marks]

    # 4. Per column: a box starts at its "<n> CP" line; the lines under it are the module name.
    grid_lines = []
    for c in range(n_cols):
        sem = header[c]["text"]
        boxes = []
        for line in _group_lines([w for w in body if col_of(w) == c]):
            if CP_LINE.match(line):
                boxes.append([line, []])
            elif not boxes:
                return None        # text above the first CP label -> layout not understood
            else:
                boxes[-1][1].append(line)
        for cp, name_lines in boxes:
            if not name_lines:
                return None        # CP label with no module name -> layout not understood
            grid_lines.append(f"Semester {sem}: {' '.join(name_lines)} ({cp})")

    sections = ["\n".join(_group_lines(preamble)),
                "\n".join(mobility + grid_lines),
                "\n".join(_group_lines(legend))]
    text = "\n\n".join(s for s in sections if s)

    # 5. Safety: we only rearranged words - every word on the page must appear in the output.
    norm = lambda t: t.strip("():")
    missing = Counter(norm(w["text"]) for w in words) - Counter(norm(t) for t in text.split())
    if missing:
        return None
    return text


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
    # "general": information for all study programmes, not specific to the NLP master's
    scope: str | None = None
    # put in front of every chunk of the page, so the model knows what the page is for
    note: str | None = None
    # the person or office the page is the contact for (e.g. the study advisor): with the label
    # it becomes an English contact card chunk (src/ingestion/ingestion.py)
    contact_name: str | None = None
    # questions the contact card should answer ("Who is the dean of the faculty?")
    questions: tuple[str, ...] = ()
    # sections of the page that are not ingested: a chunk whose section title contains one of
    # these (case-insensitive) is dropped, e.g. the lecturer-only entries of the Stud.IP FAQ
    exclude_sections: tuple[str, ...] = ()
    # heading at which the page is cut: the heading and everything after it are not ingested
    # (e.g. "Publications" on a professor's page, whose co-author names would otherwise answer
    # questions about other people)
    stop_at: str | None = None


@dataclass(frozen=True)
class CrawlTarget:
    url: str
    category_hint: str | None = None
    seed_url: str | None = None
    # scope and note of a data_sources.yaml entry: for the configured page itself only,
    # never for the pages it links to
    scope: str | None = None
    note: str | None = None
    label: str | None = None
    contact_name: str | None = None
    questions: tuple[str, ...] = ()
    exclude_sections: tuple[str, ...] = ()
    stop_at: str | None = None


@dataclass
class CrawlConfig:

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
                    scope=entry.get("scope"),
                    note=entry.get("note"),
                    contact_name=entry.get("contact_name"),
                    questions=tuple(str(q) for q in entry.get("questions") or ()),
                    exclude_sections=tuple(str(s) for s in entry.get("exclude_sections") or ()),
                    stop_at=entry.get("stop_at"),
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


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.split()).lower() == " ".join(b.split()).lower()


def cut_html_at_heading(content: bytes, stop_at: str) -> bytes | None:
    """The page without the first heading (h1-h6) reading `stop_at` and everything after it in
    document order; None when the page has no such heading."""
    soup = BeautifulSoup(content, "html.parser")
    for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        if _same_text(heading.get_text(" "), stop_at):
            for element in list(heading.next_elements):
                element.extract()
            heading.extract()
            return str(soup).encode("utf-8")
    return None


def cut_text_at_line(text: str, stop_at: str) -> str | None:
    """The text before the first line reading `stop_at`; None when there is no such line."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _same_text(line, stop_at):
            return "\n".join(lines[:i]).rstrip()
    return None


def _table_row_to_text(header: list[str], row: list[str]) -> str | None:
    if not any(cell for cell in row):
        return None
    pairs = ", ".join(
        f"{col}={' '.join(val.split())}" for col, val in zip(header, row) if col and val
    )
    return f"Row: {pairs}" if pairs else None


_MIN_TABLE_COLUMNS = 2


_GLUED_WORDS = re.compile(r"[A-Za-z]{25,}")


def _extract_text_from_pdf(content: bytes) -> str:
    import pdfplumber
    from io import BytesIO

    page_texts: list[str] = []
    with pdfplumber.open(BytesIO(content)) as pdf:
        for page in pdf.pages:
            grid_text = extract_grid_page(page)
            if grid_text is not None:
                page_texts.append(grid_text)
                continue

            all_tables = page.find_tables()
            tables = [t for t in all_tables if max((len(r) for r in t.extract()), default=0) >= _MIN_TABLE_COLUMNS]
            table_bboxes = [t.bbox for t in tables]

            def _outside_tables(obj: dict, bboxes: list = table_bboxes) -> bool:
                return not any(
                    bbox[0] <= obj["x0"] and obj["x1"] <= bbox[2]
                    and bbox[1] <= obj["top"] and obj["bottom"] <= bbox[3]
                    for bbox in bboxes
                )

            narrative_page = page.filter(_outside_tables)
            narrative_text = (narrative_page.extract_text() or "").strip()
            if _GLUED_WORDS.search(narrative_text):
                tighter = (narrative_page.extract_text(x_tolerance=1.5) or "").strip()
                if not _GLUED_WORDS.search(tighter):
                    narrative_text = tighter

            table_blocks: list[str] = []
            for table in tables:
                rows = table.extract()
                if not rows:
                    continue
                header = [(cell or "").strip() for cell in rows[0]]
                for raw_row in rows[1:]:
                    row_text = _table_row_to_text(header, [(cell or "").strip() for cell in raw_row])
                    if row_text:
                        table_blocks.append(row_text)

            # Joined with blank lines (not single "\n") so chunk_text()'s paragraph
            # splitter treats the narrative block and each table row as separate
            # paragraphs, instead of gluing them into one blob that gets fragmented
            # on arbitrary sentence/size boundaries and buries the row data.
            page_parts = [part for part in (narrative_text, "\n\n".join(table_blocks)) if part]
            if page_parts:
                page_texts.append("\n\n".join(page_parts))

    return "\n\n".join(page_texts).strip()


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
    content = response.content
    content_type = response.headers.get("content-type", "")
    is_pdf = "pdf" in content_type.lower() or url.lower().endswith(".pdf")
    if not is_pdf and target.stop_at:
        content = cut_html_at_heading(content, target.stop_at)
        if content is None:
            # fails closed: the whole page would bring in the part that was to be left out
            logger.warning("stop_at %r is not a heading of %s; the page is left out",
                           target.stop_at, url)
            return None
        logger.info("Cut %s at the heading %r", url, target.stop_at)
    try:
        if is_pdf:
            text = _extract_text_from_pdf(content)
        else:
            text = _extract_text_from_html(content, url)
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", url, exc)
        return None

    if is_pdf and target.stop_at:
        text = cut_text_at_line(text, target.stop_at)
        if text is None:
            logger.warning("stop_at %r is not a line of %s; the PDF is left out so that the part "
                           "after it is not ingested", target.stop_at, url)
            return None

    if not text:
        logger.warning("No text extracted from %s", url)
        return None

    logger.info("Fetched and parsed %s (%d chars)", url, len(text))

    category = _detect_category(url, text, target.category_hint)
    
    doc = {
        "id": _slugify(url),
        "text": text,
        "source": url,
        "category": category,
        "url": url,
        "seed_url": target.seed_url or url,
    }
    if target.scope:
        doc["scope"] = target.scope
    if target.note:
        doc["note"] = " ".join(target.note.split())
    if target.contact_name:
        doc["contact_name"] = " ".join(target.contact_name.split())
        doc["label"] = " ".join((target.label or "").split())
        doc["questions"] = [" ".join(q.split()) for q in target.questions]
    if target.exclude_sections:
        doc["exclude_sections"] = [" ".join(s.split()) for s in target.exclude_sections]
    if not is_pdf and _structured_html_applies(url):
        # Raw HTML for src/ingestion/structured_html.py (section-aware chunking of
        # uni-trier.de pages). In memory only - never stored in ChromaDB.
        doc["html_bytes"] = content
    if is_pdf and not target.stop_at:  # the structured PDF chunks would contain the cut part
        # Raw bytes for src/ingestion/structured_pdf.py (verified structure-aware chunking
        # for a few table PDFs). In memory only - never stored in ChromaDB.
        doc["pdf_bytes"] = response.content
    return doc


def _normalize_url(url: str) -> str:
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
    if category_hint:
        return category_hint

    combined_scores = _score_category_matches(url)
    if content:
        content_scores = _score_category_matches(content[:1200])
        for category, score in content_scores.items():
            combined_scores[category] += score * 2

    best_category = max(combined_scores, key=combined_scores.get)
    if combined_scores[best_category] <= 0:
        return "general"

    logger.debug("Detected category '%s' for %s with score %s", best_category, url, combined_scores[best_category])
    return best_category


def _extract_nested_links_from_text(content: str, base_url: str) -> list[str]:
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
                scope=source.scope,
                note=source.note,
                label=source.label,
                contact_name=source.contact_name,
                questions=source.questions,
                exclude_sections=source.exclude_sections,
                stop_at=source.stop_at,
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
            content = response.content
            if target.stop_at:
                # links of the cut part (e.g. publications) are not followed either
                content = cut_html_at_heading(content, target.stop_at) or b""
            links = extract_links(content, target.url, include_text_links=config.enable_nested_links)
            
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
