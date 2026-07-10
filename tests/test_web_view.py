from fastapi.testclient import TestClient

from app.main import app


def test_index_page_renders_successfully():
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_index_page_contains_ask_controls():
    client = TestClient(app)
    response = client.get("/")

    body = response.text
    assert 'id="ask-form"' in body
    assert 'id="question"' in body
    assert 'id="answer"' in body


def test_index_page_has_no_manual_ingest_controls():
    client = TestClient(app)
    body = client.get("/").text

    assert 'id="ingest-btn"' not in body
    assert 'fetch("/ingest"' not in body


def test_index_page_calls_existing_ask_endpoint():
    client = TestClient(app)
    body = client.get("/").text

    assert 'fetch("/ask"' in body
