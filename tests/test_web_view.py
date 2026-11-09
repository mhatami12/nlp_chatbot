from fastapi.testclient import TestClient

from main import app


def test_index_page_serves_the_built_react_app():
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert '<div id="root"></div>' in response.text
    assert 'src="/assets/index-' in response.text
