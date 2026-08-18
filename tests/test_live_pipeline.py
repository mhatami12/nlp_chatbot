"""End-to-end test against the real configured data sources (network required).

Excluded by default (see pytest.ini). Run explicitly with:
    pytest -m live
"""
from pathlib import Path

import chromadb
import pytest

from src.config import settings
from src.ingestion import ingestion
from src.ingestion.web_loader import load_source_urls

pytestmark = pytest.mark.live


def test_configured_sources_file_has_urls():
    urls = load_source_urls(settings.data_sources_file)
    assert len(urls) > 0


def test_at_least_one_configured_source_is_reachable():
    urls = load_source_urls(settings.data_sources_file)
    docs = ingestion.crawl_web_documents(urls)
    assert len(docs) >= 1, "None of the configured data sources could be fetched"


def test_run_ingestion_against_real_sources(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_db"))
    collection = client.get_or_create_collection(name="live_test", metadata={"hnsw:space": "cosine"})

    result = ingestion.run_ingestion(collection, Path("data"))

    assert result.documents >= 1
    assert result.chunks == collection.count()
    assert result.chunks > 0

    hits = collection.query(query_texts=["English language proficiency requirements"], n_results=2)
    sources = [meta["source"] for meta in hits["metadatas"][0]]
    assert any(s.startswith("http") for s in sources), "Expected results sourced from a configured URL, got local fallback"
