from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.retrieval import AnswerResult
from app.schemas import SourceHit


def _fake_answer():
    return AnswerResult(
        answer="42",
        prompt="prompt",
        sources=[SourceHit(text="chunk", source="https://example.com/a", distance=0.1)],
    )


def _fee_answer():
    return AnswerResult(
        answer="The available sources mention that a fee applies, but they do not specify the amount.",
        prompt="prompt",
        sources=[
            SourceHit(
                text="The online application is finished by hitting the submit button. The evaluation fee only applies once.",
                source="https://example.com/admission",
                url="https://example.com/admission",
                distance=0.05,
                category="admission",
            ),
            SourceHit(
                text="The evaluation fee is 75 EUR for international students.",
                source="https://example.com/fee",
                url="https://example.com/fee",
                distance=0.2,
                category="tuition",
            ),
        ],
        categories_used=["admission", "tuition"],
    )


def test_ask_triggers_automatic_ingestion_before_answering():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested") as mock_ensure, \
         patch("app.api.routes.ask.answer_question", return_value=_fake_answer()):
        response = client.post("/ask", json={"question": "What is the answer?"})

    assert response.status_code == 200
    mock_ensure.assert_called_once()
    assert mock_ensure.call_args[0][0] is fake_collection
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/a"
    assert body["primary_source"]["title"] == "https://example.com/a"


def test_ask_skips_ingestion_work_when_knowledge_base_already_up_to_date():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested", return_value=None) as mock_ensure, \
         patch("app.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        response = client.post("/ask", json={"question": "What is the answer?"})

    assert response.status_code == 200
    mock_ensure.assert_called_once()
    mock_answer.assert_called_once()


def test_ask_returns_503_when_automatic_ingestion_finds_no_resources():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested", side_effect=FileNotFoundError("no sources")):
        response = client.post("/ask", json={"question": "What is the answer?"})

    assert response.status_code == 503


def test_ingest_endpoint_no_longer_exists():
    client = TestClient(app)
    response = client.post("/ingest")
    assert response.status_code == 404


def test_ask_handles_gpa_conversion_without_retrieval_pipeline():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested") as mock_ensure, \
         patch("app.api.routes.ask.answer_question") as mock_answer:
        response = client.post("/ask", json={"question": "Convert 3.5/4.0 GPA to German GPA"})

    assert response.status_code == 200
    body = response.json()
    assert "approximately 1.75" in body["answer"]
    assert body["categories_used"] == ["calculator"]
    assert body["sources"] == []
    mock_ensure.assert_not_called()
    mock_answer.assert_not_called()


def test_ask_prefers_primary_source_that_best_matches_question():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested", return_value=None), \
         patch("app.api.routes.ask.answer_question", return_value=_fee_answer()):
        response = client.post("/ask", json={"question": "How much is the admission fee?"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/fee"
    assert body["primary_source"]["category"] == "tuition"


def test_ask_ignores_local_corpus_files_as_primary_source_links():
    client = TestClient(app)
    fake_collection = Mock()

    local_file_answer = AnswerResult(
        answer="Registration info.",
        prompt="prompt",
        sources=[
            SourceHit(
                text="Some local text",
                source="mailsAndResponses.xlsx",
                url="",
                distance=0.05,
                category="email_faq",
            ),
        ],
        categories_used=["email_faq"],
    )

    with patch("app.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("app.api.routes.ask.ensure_ingested", return_value=None), \
         patch("app.api.routes.ask.answer_question", return_value=local_file_answer):
        response = client.post("/ask", json={"question": "When is exam registration?"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_source"] is None


def _make_pdf_upload_bytes(text: str = "Attached document content") -> bytes:
    import pytest

    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_ask_attachment_extracts_pdf_text_and_passes_it_to_answer_question():
    client = TestClient(app)
    fake_collection = Mock()
    pdf_bytes = _make_pdf_upload_bytes("The uploaded transcript shows a GPA of 3.8.")

    with patch("app.api.routes.attachments.get_collection", return_value=fake_collection), \
         patch("app.api.routes.attachments.ensure_ingested", return_value=None), \
         patch("app.api.routes.attachments.answer_question", return_value=_fake_answer()) as mock_answer:
        response = client.post(
            "/ask/attachment",
            data={"question": "What is my GPA?", "k": "4"},
            files={"file": ("transcript.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["attachment_used"] == "transcript.pdf"
    mock_answer.assert_called_once()
    call_kwargs = mock_answer.call_args.kwargs
    assert "GPA of 3.8" in call_kwargs["attachment_text"]


def test_ask_attachment_rejects_non_pdf_upload():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("app.api.routes.attachments.get_collection", return_value=fake_collection):
        response = client.post(
            "/ask/attachment",
            data={"question": "What does this say?"},
            files={"file": ("photo.png", b"not a pdf", "image/png")},
        )

    assert response.status_code == 400
