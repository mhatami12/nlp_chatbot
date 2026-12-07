"""Section-aware chunks for uni-trier.de web pages.

Why: the generic HTML extractor (web_loader._extract_text_from_html) flattens a page with
get_text(separator="\\n"), which
  - deletes every <header> tag - on uni-trier.de the SECTION TITLES are in <header> tags
    too, so all section headings were lost,
  - puts every link / bold word on its own line ("An internship is\\nnot compulsory\\n..."),
  - keeps tab menus ("Competences | Course Content | ...") and image credits,
and normal chunking then cut the page into ~300-character, context-free pieces.

Here the page's #content area is read in document order: every heading starts a section,
inline text stays in its sentence (links as "text (url)"), lists keep their nesting,
table rows become one line each, FAQ question/answer pairs and contact cards stay
together. Each chunk starts with "<page title> – <section>:".

Fails closed: a page without the uni-trier #content layout, or one where any content word
would be missing from the output, raises StructureError and ingestion uses the old path.
The document text used by the fact extractors (doc["text"]) is not touched.
"""
import re
import sys
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from src.ingestion.structured_pdf import StructureError

DOCUMENT_TYPE = "web_page"
MAX_CHUNK_CHARS = 1000
SMALL_SECTION_CHARS = 250          # a sub-section below this joins its sibling
MAX_LEAD_CHARS = 400               # a list introduction longer than this is not repeated
_LIST_ITEM = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+\S")
# sidebar widgets whose links are worth keeping (the other widgets are site navigation)
LINK_WIDGET_HEADINGS = {"Information on the degree program"}

_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCKS = _HEADINGS | {
    "div", "section", "article", "header", "footer", "aside", "nav", "figure", "ul", "ol", "li",
    "table", "thead", "tbody", "tfoot", "tr", "td", "th", "p", "dl", "dt", "dd", "address",
    "blockquote", "details", "summary", "form", "fieldset", "html", "body", "main", "pre",
}
_SKIP = {"script", "style", "noscript", "form", "iframe", "svg", "figcaption", "img", "template"}
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?)])")
_SPACE_AFTER_OPEN = re.compile(r"([(])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_TITLE_SUFFIX = re.compile(r"\s*[|–-]\s*Universität Trier\s*$")


def applies_to(url: str) -> bool:
    return urlparse(url).netloc.endswith("uni-trier.de") and not url.lower().endswith(".pdf")


# "Summer semester 2027 (Apr 1st 2027 - Sep 31st 2027)": the bracket is when the semester runs,
# but the model gave its end as the application deadline ("ends on September 31st", 2026-11-23),
# so it is labelled as the semester period
_DATE_IN_PERIOD = r"[A-Za-zäöü]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?\.?,?\s+\d{4}|\d{1,2}\.\s?\d{1,2}\.\s?\d{4}"
_SEMESTER_PERIOD = re.compile(
    rf"(\b(?:winter|summer|sommer)\s*semester\s+\d{{4}}(?:\s*/\s*\d{{2,4}})?)\s*"
    rf"\(\s*((?:{_DATE_IN_PERIOD})\s*[-–]\s*(?:{_DATE_IN_PERIOD}))\s*\)",
    re.IGNORECASE,
)


def _label_semester_period(text: str) -> str:
    # "(semester runs ...)" alone was still answered as the deadline ("ends on September 31st")
    return _SEMESTER_PERIOD.sub(r"\1 (semester runs \2; this is not an application deadline)", text)


def _clean(text: str) -> str:
    text = " ".join(text.split())
    text = _SPACE_AFTER_OPEN.sub(r"\1", _SPACE_BEFORE_PUNCT.sub(r"\1", text))
    return _label_semester_period(text)


def _email(a: Tag) -> str:
    """Obfuscated e-mail links: 'name <i fa-at> uni-trier <i fa-circle> de'."""
    out = []
    for node in a.descendants:
        if isinstance(node, NavigableString):
            out.append(node.strip())
        elif isinstance(node, Tag) and node.name == "i":
            classes = node.get("class", [])
            out.append("@" if "fa-at" in classes else "." if "fa-circle" in classes else "")
    return "".join(out)


def _inline(tag: Tag, base_url: str) -> str:
    parts = []
    for node in tag.children:
        if isinstance(node, NavigableString):
            parts.append(str(node))
        elif not isinstance(node, Tag) or node.name in _SKIP or node.name in ("ul", "ol", "table"):
            continue
        elif node.name == "a":
            if node.get("data-mailto-token"):
                parts.append(f" {_email(node)} ")
                continue
            text = _inline(node, base_url)
            href = (node.get("href") or "").strip()
            if text and href and not href.startswith(("#", "mailto:", "tel:", "javascript:")):
                parts.append(f" {text} ({urljoin(base_url, href)}) ")
            else:
                parts.append(f" {text} ")
        elif node.name == "br":
            parts.append(" ")
        else:
            parts.append(f" {_inline(node, base_url)} ")
    return _clean("".join(parts))


def _has_block_child(tag: Tag) -> bool:
    return any(isinstance(c, Tag) and c.name in _BLOCKS for c in tag.descendants)


def _is_tab_menu(p: Tag) -> bool:
    links = p.find_all("a")
    return len(links) >= 2 and all("#" in (a.get("href") or "") for a in links) and \
        len(_clean(p.get_text(" ")).replace("|", "")) <= sum(len(a.get_text()) for a in links) + 10


class _Reader:
    """Walks #content in document order and collects (heading path, unit) pairs."""

    def __init__(self, base_url: str, title: str = ""):
        self.base_url = base_url
        self.title = title
        self.page_heading_seen = False
        self.path: list[tuple[int, str]] = []       # [(heading level, text)]
        self.used: list[bool] = []                  # did the heading get content?
        self.units: list[tuple[str, str]] = []      # [(section name, text unit)]

    def section(self) -> str:
        return " – ".join(t for _, t in self.path)

    def add(self, text: str):
        if text:
            self.units.append((self.section(), text))
            if self.used:
                self.used[-1] = True

    def heading(self, tag: Tag):
        text = _inline(tag, self.base_url)
        if not text:
            return
        if not self.page_heading_seen and self.title and self.title.lower() in text.lower():
            # the page's own title as first heading: not a section of its own (it is in
            # every chunk's prefix already); only words it adds are kept, as a line
            self.page_heading_seen = True
            if set(re.findall(r"\w+", text.lower())) - set(re.findall(r"\w+", self.title.lower())):
                self.add(text)
            return
        self.page_heading_seen = True
        level = int(tag.name[1])
        while self.path and self.path[-1][0] >= level:
            self._pop()
        self.path.append((level, text))
        self.used.append(False)

    def _pop(self):
        """Leaves a heading; one that got no content of its own becomes a line."""
        _, text = self.path[-1]
        used = self.used.pop()
        self.path.pop()
        if not used:
            self.add(text)

    def finish(self):
        while self.path:
            self._pop()

    def list_lines(self, ul: Tag, depth: int = 0) -> list[str]:
        lines = []
        for li in ul.find_all("li", recursive=False):
            if _has_block_child(li) and not li.find(["ul", "ol"], recursive=False):
                inner = _Reader(self.base_url)
                inner.walk(li)
                inner.finish()
                text = "\n".join(u for _, u in inner.units)
                if text:
                    lines.append("  " * depth + "- " + text.replace("\n", " "))
                continue
            text = _inline(li, self.base_url)
            if text:
                lines.append("  " * depth + "- " + text)
            for sub in li.find_all(["ul", "ol"], recursive=False):
                lines += self.list_lines(sub, depth + 1)
        return lines

    def table_lines(self, table: Tag) -> list[str]:
        rows = [[_inline(c, self.base_url) for c in tr.find_all(["th", "td"], recursive=False)]
                for tr in table.find_all("tr")]
        rows = [r for r in rows if any(r)]
        if not rows:
            return []
        header = rows[0] if table.find("th") else None
        body = rows[1:] if header else rows
        as_labels = bool(header) and all(len(r) == len(header) for r in body) and \
            all(any(r[i] for r in body) for i in range(len(header)))
        lines = [] if as_labels or not header else [" | ".join(c for c in header if c)]
        for row in body:
            if as_labels:
                lines.append("; ".join(f"{h}: {v}" if h else v for h, v in zip(header, row) if v))
            else:
                lines.append(" | ".join(c for c in row if c))
        return lines

    def walk(self, node: Tag):
        for child in node.children:
            if isinstance(child, NavigableString):
                self.add(_clean(str(child)))
                continue
            if not isinstance(child, Tag) or child.name in _SKIP:
                continue
            classes = child.get("class", [])
            if child.name in _HEADINGS:
                self.heading(child)
            elif "faq-question-wrapper" in classes:
                q = child.find(class_="faq-question")
                a = child.find(class_="faq-answer")
                inner = _Reader(self.base_url)
                if a:
                    inner.walk(a)
                    inner.finish()
                answer = " ".join(u for _, u in inner.units)
                self.add(f"Q: {_inline(q, self.base_url) if q else ''}\nA: {answer}".strip())
            elif "businesscard" in classes:
                inner = _Reader(self.base_url)
                inner.walk(child)
                inner.finish()
                self.add("; ".join(u for _, u in inner.units))
            elif child.name in ("ul", "ol"):
                for line in self.list_lines(child):
                    self.add(line)
            elif child.name == "table":
                for line in self.table_lines(child):
                    self.add(line)
            elif child.name == "p" and _is_tab_menu(child):
                continue
            elif child.name in ("p", "dt", "dd", "address", "blockquote", "summary", "pre") \
                    or not _has_block_child(child):
                self.add(_inline(child, self.base_url))
            else:
                self.walk(child)


def _split_words(text: str, limit: int) -> list[str]:
    out, current = [], ""
    for word in text.split(" "):
        if current and len(current) + 1 + len(word) > limit:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    return out + ([current] if current else [])


def _pack(prefix: str, units: list[str]) -> list[str]:
    """Units -> chunks of at most MAX_CHUNK_CHARS (prefix line included). A unit that is
    too long is split at sentence ends, and a sentence that is still too long (e.g. a
    table row full of links) at word boundaries."""
    limit = MAX_CHUNK_CHARS - len(prefix) - 1
    pieces = []
    for unit in units:
        if len(unit) <= limit:
            pieces.append(unit)
            continue
        for sentence in (s for s in _SENTENCE_END.split(unit) if s):
            pieces += [sentence] if len(sentence) <= limit else _split_words(sentence, limit)
    chunks, current = [], []
    lead = ""          # the sentence that introduces the list being packed ("The following tests are accepted ...:")
    for piece in pieces:
        is_item = bool(_LIST_ITEM.match(piece))
        if current and len(prefix) + sum(len(p) + 1 for p in current) + len(piece) + 1 > MAX_CHUNK_CHARS:
            chunks.append("\n".join([prefix] + current))
            # a list cut by the size limit: its continuation starts with the list's own
            # introduction again, so "- TOEFL ..." is not read without "The following tests
            # are accepted ..." (observed 2026-10-12 on the proof-of-English page)
            fits = lead and len(prefix) + len(lead) + len(piece) + 2 <= MAX_CHUNK_CHARS
            current = [lead] if is_item and fits else []
        current.append(piece)
        if not is_item:
            lead = piece if len(piece) <= MAX_LEAD_CHARS else ""
    if current:
        chunks.append("\n".join([prefix] + current))
    return chunks


def _prefix(title: str, section: str) -> str:
    text = f"{title} – {section}" if section else title
    return text if text.endswith(("?", ":")) else text + ":"


def page_title(soup: BeautifulSoup) -> str:
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    return _clean(_TITLE_SUFFIX.sub("", title))


def build_structured_html_chunks(html: bytes | str, url: str) -> list[tuple[str, dict]]:
    """[(chunk text, extra metadata)] for one uni-trier.de page. Raises StructureError."""
    if not applies_to(url):
        raise StructureError(f"{url} is not a uni-trier.de web page")
    soup = BeautifulSoup(html, "html.parser")
    content = soup.find(id="content")
    if content is None:
        raise StructureError("no #content element (different page layout)")
    for tag in content.find_all(list(_SKIP)):
        tag.decompose()
    for p in content.find_all("p"):
        if _is_tab_menu(p):
            p.decompose()
    title = page_title(soup)
    if not title:
        raise StructureError("page has no title")

    reader = _Reader(url, title)
    reader.walk(content)
    reader.finish()
    raw_texts = [content.get_text(" ")]
    for widget in soup.select("#widgets div.frame"):
        header = widget.find("header")
        if header and header.get_text(" ", strip=True) in LINK_WIDGET_HEADINGS and widget.find("ul"):
            reader.path, reader.used = [(1, header.get_text(" ", strip=True))], [True]
            for line in reader.list_lines(widget.find("ul")):
                reader.add(line)
            reader.path, reader.used = [], []
            raw_texts.append(widget.find("ul").get_text(" "))
    if not reader.units:
        raise StructureError("no content found")

    # group consecutive units by section, then merge small neighbouring sections
    sections: list[tuple[str, list[str]]] = []
    for name, unit in reader.units:
        if sections and sections[-1][0] == name:
            sections[-1][1].append(unit)
        else:
            sections.append((name, [unit]))
    merged: list[tuple[str, list[str]]] = []
    for name, units in sections:
        size = sum(len(u) + 1 for u in units)
        if merged:
            prev_name, prev_units = merged[-1]
            prev_size = sum(len(u) + 1 for u in prev_units)
            same_parent = bool(name) and bool(prev_name) and name.split(" – ")[0] == prev_name.split(" – ")[0]
            # a small sub-section joins the previous section of the same parent heading,
            # with its own heading as a line (e.g. several short FAQ groups)
            if size < SMALL_SECTION_CHARS and same_parent and \
                    prev_size + size + len(name) + 2 <= MAX_CHUNK_CHARS - len(title) - 3:
                prev_units.extend([f"{name}:" if name else ""] + units if name != prev_name else units)
                merged[-1] = (prev_name, [u for u in prev_units if u])
                continue
        merged.append((name, list(units)))

    chunks = []
    for name, units in merged:
        for text in _pack(_prefix(title, name), units):
            chunks.append((text, {"content_type": "section", "section": name or "(page)"}))

    out_words = set(re.findall(r"\w+", " ".join(t for t, _ in chunks).lower()))
    lost = sorted({w for raw in raw_texts for w in re.findall(r"\w+", raw.lower())} - out_words)
    if lost:
        raise StructureError(f"words missing from the structured output: {lost[:20]}")
    return chunks


if __name__ == "__main__":
    # python -m src.ingestion.structured_html <page.html> <url>
    for i, (text, meta) in enumerate(build_structured_html_chunks(open(sys.argv[1], "rb").read(), sys.argv[2])):
        print("=" * 90)
        print(i, meta, len(text), "chars")
        print(text)
