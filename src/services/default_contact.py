"""Default contact for questions the knowledge base cannot answer.

When nothing in the sources matches a question, the reply is the fixed not-covered text
(multipart.NOTHING_COVERED_TEXT). This module adds the study advisor to that reply, so the
user always gets a person and a link to turn to instead of a dead end.

The contact comes from the data_sources.yaml entry marked `default_contact: true`
(older files: `category: default contact`): its `url` is the advisor's contact page and
`contact_name` the advisor's name, e.g.

  - url: https://www.uni-trier.de/.../studienberatung
    category: contact
    default_contact: true
    label: Study advisory for Computer Linguistics and Digital Humanities, ...
    contact_name: Dr. Simon Werner

With the flag the page keeps a normal category, so it is also ingested and found like
every other source.

Change the contact there; no code change is needed."""
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from src.config import settings

logger = logging.getLogger(__name__)

DEFAULT_CONTACT_CATEGORY = "default contact"
# used when the entry has no contact_name
FALLBACK_CONTACT_NAME = "the study advisory"


@dataclass(frozen=True)
class DefaultContact:
    name: str
    url: str
    label: str | None = None


@lru_cache(maxsize=4)
def load_default_contact(path: Path | None = None) -> DefaultContact | None:
    """The first data_sources.yaml entry marked as default contact, or None if
    there is none (or the file is missing). Cached: the file is read once per path."""
    path = path or settings.data_sources_file
    if not path.exists():
        logger.warning("Data sources file not found, no default contact: %s", path)
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for entry in data.get("sources") or []:
        if not isinstance(entry, dict) or not entry.get("url"):
            continue
        flagged = entry.get("default_contact") is True
        if not flagged and str(entry.get("category", "")).strip().lower() != DEFAULT_CONTACT_CATEGORY:
            continue
        contact = DefaultContact(
            name=str(entry.get("contact_name") or FALLBACK_CONTACT_NAME).strip(),
            url=str(entry["url"]).strip(),
            label=entry.get("label"),
        )
        logger.info("Default contact: %s (%s)", contact.name, contact.url)
        return contact
    logger.warning("No '%s' entry in %s", DEFAULT_CONTACT_CATEGORY, path)
    return None


def format_default_contact(contact: DefaultContact) -> str:
    """The contact block added under the not-covered reply. The URL stands on its own line
    with nothing after it, so the chat UI turns it into a clickable link."""
    return (
        f"For questions about your studies, you can contact the study advisor {contact.name}.\n"
        f"Contact details: {contact.url}"
    )


def with_default_contact(answer: str, contact: DefaultContact | None = None) -> str:
    """answer followed by the default contact block; answer unchanged when no default
    contact is configured or the block is already there."""
    contact = contact or load_default_contact()
    if contact is None or contact.url in answer:
        return answer
    return f"{answer}\n\n{format_default_contact(contact)}"
