"""Shared by build_structured_html_test_collection.py and replace_web_page_chunks.py:
works out, page by page, which plain chunks of a web page would be replaced by the
section-aware chunks of src/ingestion/structured_html.py. Read-only.
"""
import os
import sys
from dataclasses import dataclass, field

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ingestion.ingestion import CHUNK_STRATEGY_VERSION  # noqa: E402
from src.ingestion.structured_html import DOCUMENT_TYPE, applies_to, build_structured_html_chunks  # noqa: E402
from src.ingestion.structured_pdf import StructureError, chunk_id, structured_metadata  # noqa: E402


@dataclass
class PagePlan:
    url: str
    old_ids: list = field(default_factory=list)
    new_ids: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    metadatas: list = field(default_factory=list)
    skipped: str = ""          # why the page keeps its old chunks ("" = will be replaced)


def plan(collection, url_contains: str | None = None) -> list[PagePlan]:
    """One PagePlan per uni-trier.de web page in the collection. Only plain chunks
    (synthesized == False) are replaced; synthesized fact chunks always stay."""
    by_url: dict[str, list[tuple[str, dict]]] = {}
    for off in range(0, collection.count(), 500):
        b = collection.get(include=["metadatas"], limit=500, offset=off)
        for cid, m in zip(b["ids"], b["metadatas"]):
            url = m.get("url", "")
            if applies_to(url) and not m.get("synthesized") and (not url_contains or url_contains in url):
                by_url.setdefault(url, []).append((cid, m))
    plans = []
    for url in sorted(by_url):
        p = PagePlan(url=url, old_ids=[cid for cid, _ in by_url[url]])
        plans.append(p)
        categories = {m.get("category") for _, m in by_url[url]}
        if len(categories) != 1:
            p.skipped = f"more than one category: {categories}"
            continue
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            chunks = build_structured_html_chunks(r.content, url)
        except (requests.RequestException, StructureError) as exc:
            p.skipped = f"{type(exc).__name__}: {str(exc)[:120]}"
            continue
        category = categories.pop()
        p.new_ids = [chunk_id(url, i) for i in range(len(chunks))]
        p.texts = [t for t, _ in chunks]
        p.metadatas = [structured_metadata(url, category, DOCUMENT_TYPE, extra, CHUNK_STRATEGY_VERSION)
                       for _, extra in chunks]
    return plans


def summary(plans: list[PagePlan]) -> str:
    done = [p for p in plans if not p.skipped]
    lines = [f"{len(plans)} web page(s): {len(done)} get section-aware chunks, "
             f"{len(plans) - len(done)} keep their old chunks",
             f"chunks of the replaced pages: {sum(len(p.old_ids) for p in done)} old -> "
             f"{sum(len(p.new_ids) for p in done)} new"]
    for p in plans:
        if p.skipped:
            lines.append(f"  keep  {p.url}  ({p.skipped})")
    return "\n".join(lines)
