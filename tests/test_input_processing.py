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


def test_questions_without_words_are_meaningless():
    for raw in ["^^^^.--^-----", ("^^^^.--^-----" * 400)[:5000], "???", "123 456", ".... ---- !!!! a"]:
        cleaned = ip.sanitize_query(raw)
        assert not cleaned or ip.meaningless_reason(cleaned) == ip.NOT_A_QUESTION, raw


def test_the_same_word_over_and_over_is_meaningless():
    assert ip.meaningless_reason(" ".join(["hello"] * 60)) is not None


def test_real_questions_are_not_rejected():
    for question in [
        "How can I apply?",
        "ECTS?",
        "How many credits is MA2NLP2001?",
        "Is this page still valid? https://www.uni-trier.de/en/studies/application-admission/faq?id=18269",
        "Wann beginnt das Wintersemester für Masterstudierende?",
        "My GPA is 3.4 out of 4.0, what is it in the German system?",
    ]:
        assert ip.meaningless_reason(ip.sanitize_query(question)) is None, question


def test_sanitize_keeps_the_line_breaks_typed_with_shift_enter():
    text = "I want to apply.\r\n1.   When can I apply?  \n\n\n\n2.\tIs there an interview?"
    assert ip.sanitize_query(text) == "I want to apply.\n1. When can I apply?\n\n2. Is there an interview?"
