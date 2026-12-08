from unittest.mock import patch

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from src.ingestion import ingestion
from src.ingestion.web_loader import SourceConfig


class DeterministicEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [
            [float(len(text)), float(sum(ord(char) for char in text) % 1000)]
            for text in input
        ]

    @staticmethod
    def name() -> str:
        return "test"

    @staticmethod
    def build_from_config(_config: dict) -> "DeterministicEmbeddingFunction":
        return DeterministicEmbeddingFunction()

    def get_config(self) -> dict:
        return {}


class FakeCollection:
    def __init__(self, n: int = 0, metadata: dict | None = None, chunks_by_url: dict | None = None):
        self._n = n
        self._metadata = metadata or {"chunk_strategy": ingestion.CHUNK_STRATEGY_VERSION}
        # Maps a source URL to the list of metadata dicts "stored" for its chunks,
        # so tests can simulate what a live collection.get(where={"url": ...}) would
        # return for the category-drift check. Absent from this dict == no chunks
        # for that URL yet, same as a real collection.get() finding nothing.
        self._chunks_by_url = chunks_by_url or {}

    def count(self) -> int:
        return self._n

    def peek(self, limit: int = 1):
        if self._n == 0:
            return {"metadatas": []}
        return {"metadatas": [self._metadata]}

    def get(self, where=None, include=None):
        url = (where or {}).get("url")
        return {"metadatas": self._chunks_by_url.get(url, [])}


def test_load_all_documents_uses_web_sources_when_available(tmp_path, monkeypatch):
    sources_file = tmp_path / "sources.yaml"
    sources_file.write_text("sources:\n  - https://example.com/a\n")
    monkeypatch.setattr(ingestion.settings, "data_sources_file", sources_file)

    fake_docs = [{"id": "a", "text": "hello", "source": "https://example.com/a"}]
    with patch("src.ingestion.ingestion.crawl_web_documents", return_value=fake_docs) as mock_crawl:
        docs = ingestion.load_all_documents(tmp_path)

    mock_crawl.assert_called_once()
    assert mock_crawl.call_args[0][0] == [SourceConfig(url="https://example.com/a")]
    assert docs == fake_docs


def test_load_all_documents_falls_back_to_local_when_all_sources_fail(tmp_path, monkeypatch):
    sources_file = tmp_path / "sources.yaml"
    sources_file.write_text("sources:\n  - https://example.com/a\n")
    monkeypatch.setattr(ingestion.settings, "data_sources_file", sources_file)

    (tmp_path / "faq.txt").write_text("Local fallback content.")

    with patch("src.ingestion.ingestion.crawl_web_documents", return_value=[]):
        docs = ingestion.load_all_documents(tmp_path)

    assert len(docs) == 1
    assert docs[0]["source"] == "faq.txt"


def test_load_all_documents_can_refuse_local_fallback_during_refresh(tmp_path, monkeypatch):
    sources_file = tmp_path / "sources.yaml"
    sources_file.write_text("sources:\n  - https://example.com/a\n")
    monkeypatch.setattr(ingestion.settings, "data_sources_file", sources_file)

    with patch("src.ingestion.ingestion.crawl_web_documents", return_value=[]):
        try:
            ingestion.load_all_documents(tmp_path, allow_local_fallback=False)
            assert False, "Expected RemoteSourcesUnavailableError"
        except ingestion.RemoteSourcesUnavailableError:
            pass


def test_load_all_documents_falls_back_when_no_urls_configured(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion.settings, "data_sources_file", tmp_path / "missing.yaml")
    (tmp_path / "faq.txt").write_text("Local fallback content.")

    docs = ingestion.load_all_documents(tmp_path)

    assert len(docs) == 1
    assert docs[0]["source"] == "faq.txt"


def test_chunk_text_produces_overlapping_chunks():
    text = "a" * 700
    chunks = ingestion.chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) == 3
    assert chunks[0] == "a" * 300


def test_chunk_text_preserves_paragraph_starts():
    text = "Admission requirements include proof of degree.\n\nEnglish proficiency is mandatory."
    chunks = ingestion.chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) >= 1
    assert chunks[0].startswith("Admission requirements")


def test_run_ingestion_end_to_end_with_real_chroma(tmp_path, monkeypatch):
    import chromadb

    monkeypatch.setattr(ingestion.settings, "data_sources_file", tmp_path / "missing.yaml")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "faq.txt").write_text("Refunds are available within 30 days of purchase.")

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_db"))
    collection = client.get_or_create_collection(
        name="test",
        metadata={"hnsw:space": "cosine"},
        embedding_function=DeterministicEmbeddingFunction(),
    )

    result = ingestion.run_ingestion(collection, data_dir)

    assert result.documents == 1
    assert result.chunks == collection.count()
    assert result.chunks > 0

    hits = collection.query(query_texts=["refund policy"], n_results=1)
    assert hits["metadatas"][0][0]["source"] == "faq.txt"


def test_ingest_documents_adds_combined_fee_facts_chunk_when_both_pages_present(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_db"))
    collection = client.get_or_create_collection(
        name="test",
        metadata={"hnsw:space": "cosine"},
        embedding_function=DeterministicEmbeddingFunction(),
    )

    documents = [
        {
            "id": "faq-page",
            "source": "https://example.com/faq",
            "url": "https://example.com/faq",
            "category": "contact",
            "text": (
                "Is there an application fee?\n"
                "No, Trier University does not ask for an application fee.\n"
                "Only for the evaluation of international school and/or University degrees "
                "Trier University asks for a\nevaluation fee\n."
            ),
        },
        {
            "id": "evaluation-fee-page",
            "source": "https://example.com/evaluation-fee",
            "url": "https://example.com/evaluation-fee",
            "category": "tuition",
            "text": (
                "The University of Trier charges an evaluation fee of 70 Euro if the "
                "admissions office has to evaluate international certificates and diplomas.\n\n"
                "The evaluation fee is charged only once, even if you apply for more than "
                "one programme."
            ),
        },
    ]

    chunk_count = ingestion.ingest_documents(collection, documents)
    assert chunk_count > 0

    all_chunks = collection.get(include=["documents", "metadatas"])
    synthesized = [
        (doc, meta)
        for doc, meta in zip(all_chunks["documents"], all_chunks["metadatas"])
        if meta.get("synthesized")
    ]
    # Exactly one synthesized chunk: the combined fee-facts chunk, not two separate ones.
    assert len(synthesized) == 1
    combined_text, combined_meta = synthesized[0]
    assert "70 Euro" in combined_text
    assert "does not charge a general application fee" in combined_text
    assert combined_meta["url"] == "https://example.com/evaluation-fee"

    non_synthesized = [meta for meta in all_chunks["metadatas"] if not meta.get("synthesized")]
    assert len(non_synthesized) >= 1


def test_ingest_documents_does_not_synthesize_fee_facts_when_only_one_page_present(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_db"))
    collection = client.get_or_create_collection(
        name="test",
        metadata={"hnsw:space": "cosine"},
        embedding_function=DeterministicEmbeddingFunction(),
    )

    documents = [
        {
            "id": "evaluation-fee-page",
            "source": "https://example.com/evaluation-fee",
            "url": "https://example.com/evaluation-fee",
            "category": "tuition",
            "text": (
                "The University of Trier charges an evaluation fee of 70 Euro if the "
                "admissions office has to evaluate international certificates and diplomas."
            ),
        }
    ]

    ingestion.ingest_documents(collection, documents)

    all_chunks = collection.get(include=["metadatas"])
    assert all(not meta.get("synthesized") for meta in all_chunks["metadatas"])


def test_ingest_documents_does_not_synthesize_fact_chunk_for_unrelated_page(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_db"))
    collection = client.get_or_create_collection(
        name="test",
        metadata={"hnsw:space": "cosine"},
        embedding_function=DeterministicEmbeddingFunction(),
    )

    documents = [
        {
            "id": "unrelated-page",
            "source": "https://example.com/programs",
            "url": "https://example.com/programs",
            "category": "programs",
            "text": "This page describes the NLP master's program curriculum and modules.",
        }
    ]

    ingestion.ingest_documents(collection, documents)

    all_chunks = collection.get(include=["metadatas"])
    assert all(not meta.get("synthesized") for meta in all_chunks["metadatas"])


def test_needs_ingestion_true_when_collection_empty():
    assert ingestion.needs_ingestion(FakeCollection(n=0)) is True


def test_needs_ingestion_false_when_collection_has_documents():
    assert ingestion.needs_ingestion(FakeCollection(n=5)) is False


def test_ensure_ingested_skips_when_already_up_to_date(tmp_path):
    with patch("src.ingestion.ingestion.run_ingestion") as mock_run:
        result = ingestion.ensure_ingested(FakeCollection(n=5), tmp_path)

    mock_run.assert_not_called()
    assert result is None


def test_ensure_ingested_runs_when_empty(tmp_path):
    fake_result = ingestion.IngestionResult(documents=2, chunks=4)
    with patch("src.ingestion.ingestion.run_ingestion", return_value=fake_result) as mock_run:
        result = ingestion.ensure_ingested(FakeCollection(n=0), tmp_path)

    mock_run.assert_called_once()
    assert result == fake_result


def test_ensure_ingested_only_warns_about_a_legacy_chunk_strategy(tmp_path, caplog):
    # the collection is shared: an automatic rebuild would wipe it (manual Q&A included)
    legacy = {"source": "x", "chunk_strategy": "legacy_v1"}
    with patch("src.ingestion.ingestion.run_ingestion") as mock_run:
        result = ingestion.ensure_ingested(FakeCollection(n=5, metadata=legacy), tmp_path)

    mock_run.assert_not_called()
    assert result is None
    assert "older chunk strategy" in caplog.text


def test_ensure_ingested_only_warns_about_a_category_drift(tmp_path, monkeypatch, caplog):
    # 2026-11-22: a server with an older data_sources.yaml saw a drift and wiped the shared
    # collection with several parallel rebuilds
    sources_file = _write_sources_yaml(tmp_path, "  - url: https://example.com/svp\n    category: programs\n")
    monkeypatch.setattr(ingestion.settings, "data_sources_file", sources_file)
    collection = FakeCollection(n=5, chunks_by_url={"https://example.com/svp": [{"category": "requirements"}]})
    with patch("src.ingestion.ingestion.run_ingestion") as mock_run:
        result = ingestion.ensure_ingested(collection, tmp_path)

    mock_run.assert_not_called()
    assert result is None
    assert "Category drift" in caplog.text


def test_check_knowledge_base_logs_a_failure_instead_of_stopping_the_app(tmp_path, caplog):
    with patch("src.ingestion.ingestion.ensure_ingested", side_effect=FileNotFoundError("no sources")):
        ingestion.check_knowledge_base(FakeCollection(n=0), tmp_path)

    assert "Knowledge base check at startup failed: no sources" in caplog.text


def _write_sources_yaml(tmp_path, entries: str):
    sources_file = tmp_path / "sources.yaml"
    sources_file.write_text(f"sources:\n{entries}")
    return sources_file


def test_needs_reingestion_for_category_drift_false_when_categories_match(tmp_path):
    sources_file = _write_sources_yaml(
        tmp_path,
        "  - url: https://example.com/svp\n    category: programs\n",
    )
    collection = FakeCollection(
        n=5, chunks_by_url={"https://example.com/svp": [{"category": "programs"}]}
    )

    assert ingestion._needs_reingestion_for_category_drift(collection, sources_file) is False


def test_needs_reingestion_for_category_drift_true_when_categories_mismatch(tmp_path):
    """Reproduces the live bug: data_sources.yaml declares "programs" for the NLP
    study-plan PDF, but the collection has it stored as "requirements" from a stale
    (or mis-detected) ingestion - this is exactly the drift that let the study-plan
    PDF get silently dropped by CategoryFilterPostprocessor at query time."""
    sources_file = _write_sources_yaml(
        tmp_path,
        "  - url: https://example.com/svp\n    category: programs\n",
    )
    collection = FakeCollection(
        n=5, chunks_by_url={"https://example.com/svp": [{"category": "requirements"}]}
    )

    assert ingestion._needs_reingestion_for_category_drift(collection, sources_file) is True


def test_needs_reingestion_for_category_drift_ignores_sources_without_declared_category(tmp_path):
    sources_file = _write_sources_yaml(tmp_path, "  - https://example.com/no-category\n")
    collection = FakeCollection(
        n=5, chunks_by_url={"https://example.com/no-category": [{"category": "general"}]}
    )

    assert ingestion._needs_reingestion_for_category_drift(collection, sources_file) is False


def test_needs_reingestion_for_category_drift_ignores_synthesized_chunks(tmp_path):
    """A synthesized fact chunk (e.g. combined fee-facts) is deliberately tagged with
    its own domain category regardless of the source page's declared category - that's
    not drift, so it must not be counted as a mismatch."""
    sources_file = _write_sources_yaml(
        tmp_path,
        "  - url: https://example.com/faq\n    category: contact\n",
    )
    collection = FakeCollection(
        n=5,
        chunks_by_url={
            "https://example.com/faq": [
                {"category": "contact"},
                {"category": "tuition", "synthesized": True},
            ]
        },
    )

    assert ingestion._needs_reingestion_for_category_drift(collection, sources_file) is False


def test_needs_reingestion_for_category_drift_false_when_source_not_yet_ingested(tmp_path):
    sources_file = _write_sources_yaml(
        tmp_path,
        "  - url: https://example.com/not-ingested-yet\n    category: programs\n",
    )
    collection = FakeCollection(n=5, chunks_by_url={})

    assert ingestion._needs_reingestion_for_category_drift(collection, sources_file) is False


def _timestamp_collection(tmp_path):
    import chromadb
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_ts"))
    return client.get_or_create_collection(name="timestamps", metadata={"hnsw:space": "cosine"},
                                           embedding_function=DeterministicEmbeddingFunction())


    mock_run.assert_called_once_with(collection, tmp_path, allow_local_fallback=False)
    assert result == fake_result


def test_scope_and_note_go_into_the_metadata_not_the_embedded_text():
    doc = {"note": "General information for all programmes.", "scope": "general"}
    assert ingestion._with_scope(doc, {"url": "u"}) == {
        "url": "u", "scope": "general", "source_note": "General information for all programmes."}
    assert ingestion._with_scope({}, {"url": "u"}) == {"url": "u"}


def test_a_contact_entry_gets_one_english_contact_card_per_question():
    doc = {"url": "https://www.uni-trier.de/x/studienberatung", "contact_name": "Dr. Simon Werner",
           "label": "Study advisory for Natural Language Processing"}
    assert ingestion.contact_cards(doc) == [
        "Study advisory for Natural Language Processing\n"
        "Q: Who is the contact for: Study advisory for Natural Language Processing?\n"
        "A: Dr. Simon Werner. The contact details are on the page linked below."]
    doc["questions"] = ["Who is the study advisor?", "Who is the contact person for NLP?"]
    cards = ingestion.contact_cards(doc)
    assert [c.split("\n")[1] for c in cards] == ["Q: Who is the study advisor?", "Q: Who is the contact person for NLP?"]
    assert ingestion.contact_cards({"url": "u", "label": "no contact"}) == []


def test_excluded_sections_are_dropped_and_kept_chunks_keep_their_ids(tmp_path, monkeypatch):
    import chromadb

    monkeypatch.setattr(ingestion.settings, "translate_german_chunks", False)
    collection = chromadb.PersistentClient(path=str(tmp_path / "chroma_db")).get_or_create_collection(
        name="test", metadata={"hnsw:space": "cosine"}, embedding_function=DeterministicEmbeddingFunction(),
    )
    structured = [("Chapter heading", {"section": "(page)"}),
                  ("How do I log in? With your account.", {"section": "How do I log in?"}),
                  ("Lecturers add tutors in the course.", {"section": "How can I as Dozent*in add tutors?"}),
                  ("Where is the help? Top right.", {"section": "Where is the help?"})]
    url = "https://example.com/faq"
    doc = {"id": "faq", "source": url, "url": url, "category": "stud.ip", "text": "FAQ",
           "exclude_sections": ["(page)", "als dozent*in", "AS DOZENT*IN"]}
    with patch("src.ingestion.ingestion._structured_chunks", return_value=structured):
        ingestion.ingest_documents(collection, [doc])

    ids = sorted(collection.get()["ids"])
    assert ids == [ingestion.chunk_id(url, 1), ingestion.chunk_id(url, 3)]


def test_excluded_section_ignores_pages_without_exclusions():
    assert not ingestion._excluded_section({"url": "u"}, {"section": "(page)"})
    assert not ingestion._excluded_section({"exclude_sections": ["Dozent"]}, {})
