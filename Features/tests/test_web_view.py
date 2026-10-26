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


def test_index_page_renders_clickable_links_in_response_text():
    client = TestClient(app)
    body = client.get("/").text

    assert "formatTextWithLinks" in body
    assert 'a.target = "_blank"' in body
    assert 'a.href = cleanUrl' in body


def test_index_page_omits_redundant_best_match_and_sources_containers():
    client = TestClient(app)
    body = client.get("/").text

    assert "primarySourceWrap" not in body
    assert 'sourcesWrap.className = "sources"' not in body


def test_index_page_renders_pdf_attachment_input():
    client = TestClient(app)
    body = client.get("/").text

    assert 'id="attachment"' in body
    assert 'accept="application/pdf,.pdf"' in body
    assert 'fetch("/ask/attachment"' in body


def test_index_page_lets_user_discard_selected_attachment():
    client = TestClient(app)
    body = client.get("/").text

    assert 'id="attachment-remove-btn"' in body
    assert 'attachmentInput.value = ""' in body
    assert 'attachmentRemoveBtn.addEventListener("click"' in body


def test_index_page_pins_input_form_below_scrollable_chat_log():
    client = TestClient(app)
    body = client.get("/").text

    result_panel_index = body.index('id="result-panel"')
    ask_form_index = body.index('id="ask-form"')
    assert result_panel_index < ask_form_index


def test_index_page_rolls_back_user_message_on_attachment_failure():
    client = TestClient(app)
    body = client.get("/").text

    assert "pendingUserMessage.remove()" in body


def test_index_page_has_no_manual_ingest_controls():
    client = TestClient(app)
    body = client.get("/").text

    assert 'id="ingest-btn"' not in body
    assert 'fetch("/ingest"' not in body


def test_index_page_calls_existing_ask_endpoint():
    client = TestClient(app)
    body = client.get("/").text

    assert 'fetch("/ask"' in body


def test_index_page_removes_sources_k_option():
    client = TestClient(app)
    body = client.get("/").text

    assert "Sources (k)" not in body
    assert 'name="k"' not in body


def test_index_page_renders_global_disclaimer_banner():
    client = TestClient(app)
    body = client.get("/").text

    assert 'class="disclaimer-banner"' in body
    assert "Disclaimer:" in body
    assert "verify" in body.lower()

