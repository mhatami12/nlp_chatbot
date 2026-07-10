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
