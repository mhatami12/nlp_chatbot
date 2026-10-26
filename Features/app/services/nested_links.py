import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

_SKIPPED_LINK_SCHEMES = ("mailto:", "tel:", "javascript:")


def _extract_nested_links_from_text(content: str, base_url: str) -> list[str]:
    """Extracts URLs embedded in text content (URLs not in HTML tags).

    This catches links that might be mentioned in text or hidden in content.
    """
    url_pattern = r'https?://[^\s<>"\)]*'
    text_urls = re.findall(url_pattern, content)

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

    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith("#") or href.startswith(_SKIPPED_LINK_SCHEMES):
            continue
        links.append(urljoin(base_url, href))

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
