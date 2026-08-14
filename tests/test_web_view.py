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
    assert 'id="chat-log"' in body


def test_index_page_renders_clickable_source_links_without_distance_text():
    client = TestClient(app)
    body = client.get("/").text

    assert 'link.href = sourceHref' in body
    assert 'target = "_blank"' in body
    assert 'distance.toFixed' not in body


def test_index_page_renders_primary_source_block():
    client = TestClient(app)
    body = client.get("/").text

    assert 'primarySourceWrap.className = "primary-source"' in body
    assert 'primarySourceLabel.textContent = "Best match"' in body
    assert 'data.primary_source || null' in body


def test_index_page_has_no_manual_ingest_controls():
    client = TestClient(app)
    body = client.get("/").text

    assert 'id="ingest-btn"' not in body
    assert 'fetch("/ingest"' not in body


def test_index_page_calls_existing_ask_endpoint():
    client = TestClient(app)
    body = client.get("/").text

    assert 'fetch("/ask"' in body
