from src.services import input_processing as ip


def test_sanitize_removes_html_and_symbols():
    text = "<b>Hello</b> <script>alert(1)</script> ★ wie geht's, Müller? #$^*{}[]~`|\\"
    assert ip.sanitize_query(text) == "Hello wie geht's, Müller?"


def test_sanitize_keeps_urls_as_text():
    cleaned = ip.sanitize_query("See <i>https://www.uni-trier.de/a_b?x=1&y=2</i>, thanks!")
    assert "https://www.uni-trier.de/a_b?x=1&y=2" in cleaned
    assert "<" not in cleaned


def test_urls_are_never_fetched(monkeypatch):
    import requests

    def fail(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(requests, "get", fail)
    assert ip.sanitize_query("deadline? https://example.com/info") == "deadline? https://example.com/info"
