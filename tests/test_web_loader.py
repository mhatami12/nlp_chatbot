from unittest.mock import Mock, patch

import pytest
import requests

from src.ingestion import web_loader


def test_load_source_urls_reads_yaml(tmp_path):
    config = tmp_path / "sources.yaml"
    config.write_text("sources:\n  - https://example.com/a\n  - https://example.com/b\n")

    assert web_loader.load_source_urls(config) == [
        web_loader.SourceConfig(url="https://example.com/a"),
        web_loader.SourceConfig(url="https://example.com/b"),
    ]


def test_load_source_urls_reads_structured_yaml_entries(tmp_path):
    config = tmp_path / "sources.yaml"
    config.write_text(
        "sources:\n"
        "  - url: https://example.com/a\n"
        "    category: admission\n"
        "    label: Admissions\n"
    )

    assert web_loader.load_source_urls(config) == [
        web_loader.SourceConfig(
            url="https://example.com/a",
            category="admission",
            label="Admissions",
        )
    ]


def test_load_source_urls_missing_file_returns_empty(tmp_path):
    assert web_loader.load_source_urls(tmp_path / "does_not_exist.yaml") == []


def test_load_source_urls_empty_file_returns_empty(tmp_path):
    config = tmp_path / "sources.yaml"
    config.write_text("")
    assert web_loader.load_source_urls(config) == []


def test_extract_text_from_html_strips_boilerplate():
    html = b"""
    <html><head><style>.x{color:red}</style></head>
    <body>
        <script>alert(1)</script>
        <nav>Nav bar</nav>
        <h1>Title</h1>
        <p>Real content here.</p>
        <footer>Footer text</footer>
    </body></html>
    """
    text = web_loader._extract_text_from_html(html, "https://www.uni-trier.de/page")
    assert "Real content" in text
    assert "alert(1)" not in text
    assert "Nav bar" not in text
    assert "Footer text" not in text


def test_extract_text_from_html_inlines_url_for_generic_link_text():
    html = (
        b'<html><body><p>Weitere Infos finden Sie '
        b'<a href="/en/details">hier</a>.</p></body></html>'
    )
    text = web_loader._extract_text_from_html(html, "https://www.uni-trier.de/en/page")
    assert "hier (https://www.uni-trier.de/en/details)" in text


def test_extract_text_from_html_leaves_descriptive_link_text_untouched():
    html = b'<html><body><p>Register in <a href="/en/porta">PORTA</a>.</p></body></html>'
    text = web_loader._extract_text_from_html(html, "https://www.uni-trier.de/en/page")
    assert "PORTA" in text
    assert "uni-trier.de/en/porta" not in text


def test_extract_text_from_pdf_roundtrip():
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello from PDF")
    pdf_bytes = doc.tobytes()
    doc.close()

    assert "Hello from PDF" in web_loader._extract_text_from_pdf(pdf_bytes)


def _pdf_with_word_gap(words: list[str], gap: float) -> bytes:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    x = 72.0
    for word in words:
        page.insert_text((x, 72), word, fontsize=11)
        x += fitz.get_text_length(word, fontsize=11) + gap
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_text_from_pdf_separates_words_with_narrow_gaps():
    # 2026-11-23: the CL thesis guideline came out as "Requesttheregistrationformforyourthesis..."
    words = "Request the registration form for your thesis by e-mail from your advisor".split()
    text = web_loader._extract_text_from_pdf(_pdf_with_word_gap(words, gap=2.0))
    assert "Request the registration form for your thesis" in text


def test_extract_text_from_pdf_keeps_normal_spacing_unchanged():
    words = "Hello from a normally spaced PDF line".split()
    text = web_loader._extract_text_from_pdf(_pdf_with_word_gap(words, gap=3.5))
    assert "Hello from a normally spaced PDF line" in text


def test_extract_links_resolves_relative_urls_and_skips_junk():
    html = b"""
    <html><body>
        <a href="/en/page-one">Page one</a>
        <a href="https://www.uni-trier.de/en/page-two">Page two</a>
        <a href="#section">Same-page anchor</a>
        <a href="mailto:someone@uni-trier.de">Email</a>
        <a href="tel:+491234">Phone</a>
        <a href="javascript:void(0)">JS link</a>
        <a href="https://external-site.com/other">External</a>
    </body></html>
    """
    links = web_loader.extract_links(html, "https://www.uni-trier.de/en/start")

    assert links == [
        "https://www.uni-trier.de/en/page-one",
        "https://www.uni-trier.de/en/page-two",
        "https://external-site.com/other",
    ]


def test_is_allowed_domain_matches_subdomains_only():
    allowed = ["uni-trier.de"]
    assert web_loader._is_allowed_domain("https://www.uni-trier.de/en/page", allowed)
    assert web_loader._is_allowed_domain("https://uni-trier.de/en/page", allowed)
    assert not web_loader._is_allowed_domain("https://uni-trier.de.evil.com/en/page", allowed)
    assert not web_loader._is_allowed_domain("https://external-site.com/page", allowed)


def test_crawl_web_documents_follows_internal_links_and_respects_depth():
    pages = {
        "https://www.uni-trier.de/seed": (
            b'<html><body><a href="/child">child</a>'
            b'<a href="https://external.com/x">external</a></body></html>',
            "text/html",
        ),
        "https://www.uni-trier.de/child": (
            b'<html><body><a href="/grandchild">grandchild</a></body></html>',
            "text/html",
        ),
        "https://www.uni-trier.de/grandchild": (
            b"<html><body>leaf content</body></html>",
            "text/html",
        ),
    }

    def fake_fetch(url, **kwargs):
        html, content_type = pages[url]
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": content_type}
        response.content = html
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch):
        docs = web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/seed"],
            web_loader.CrawlConfig(max_depth=1, allowed_domains=["uni-trier.de"]),
        )

    sources = {d["source"] for d in docs}
    assert sources == {
        "https://www.uni-trier.de/seed",
        "https://www.uni-trier.de/child",
    }


def test_detect_category_hint_overrides_stronger_content_signal():
    """Reproduces the live bug found on the NLP study-plan PDF: a per-semester module
    table repeats "English"/"Language" once per row, which used to out-score an
    explicitly declared "programs" category under the old +2-nudge scheme (requirements
    scored 30 vs. programs' 16). A data_sources.yaml-declared category must win
    outright, since it's the only signal in this pipeline reflecting deliberate human
    curation of what a specific document actually is."""
    content = "Language English Language English Language English Language English " * 5

    assert web_loader._detect_category("https://example.com/study-plan.pdf", content, "programs") == "programs"


def test_detect_category_falls_back_to_heuristic_without_a_hint():
    assert web_loader._detect_category("https://example.com/page", "Tuition fees and payment", None) == "tuition"


def test_crawl_web_documents_uses_configured_category_for_the_seed_itself():
    pages = {
        "https://www.uni-trier.de/seed": (
            b"<html><body>Seed page with no category keywords.</body></html>",
            "text/html",
        ),
    }

    def fake_fetch(url, **kwargs):
        html, content_type = pages[url]
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": content_type}
        response.content = html
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch):
        docs = web_loader.crawl_web_documents(
            [web_loader.SourceConfig(url="https://www.uni-trier.de/seed", category="tuition")],
            web_loader.CrawlConfig(max_depth=0, allowed_domains=["uni-trier.de"]),
        )

    assert docs[0]["category"] == "tuition"


def test_crawl_web_documents_does_not_propagate_seed_category_to_nested_links():
    """A page discovered by following a link must not inherit its parent's configured
    category - that's how an unrelated department's page (near-zero category signal of
    its own) ended up mislabeled "admission" and slipped past the retrieval filter."""
    pages = {
        "https://www.uni-trier.de/seed": (
            b'<html><body><a href="/child">child</a></body></html>',
            "text/html",
        ),
        "https://www.uni-trier.de/child": (
            b"<html><body>Unrelated department information page.</body></html>",
            "text/html",
        ),
    }

    def fake_fetch(url, **kwargs):
        html, content_type = pages[url]
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": content_type}
        response.content = html
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch):
        docs = web_loader.crawl_web_documents(
            [web_loader.SourceConfig(url="https://www.uni-trier.de/seed", category="tuition")],
            web_loader.CrawlConfig(max_depth=1, allowed_domains=["uni-trier.de"]),
        )

    nested_doc = next(doc for doc in docs if doc["url"] == "https://www.uni-trier.de/child")
    assert nested_doc["seed_url"] == "https://www.uni-trier.de/seed"
    assert nested_doc["category"] == "general"


def test_crawl_web_documents_visits_each_url_once():
    call_count = {"n": 0}

    def fake_fetch(url, **kwargs):
        call_count["n"] += 1
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        response.content = b'<html><body><a href="/a">a</a><a href="/b">b</a></body></html>'
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch):
        web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/a", "https://www.uni-trier.de/b"],
            web_loader.CrawlConfig(max_depth=2, allowed_domains=["uni-trier.de"]),
        )

    assert call_count["n"] == 2


def test_normalize_url_collapses_trailing_slash_variants():
    assert web_loader._normalize_url("https://www.uni-trier.de/en") == web_loader._normalize_url(
        "https://www.uni-trier.de/en/"
    )


def test_crawl_web_documents_dedupes_trailing_slash_variants_across_links():
    def fake_fetch(url, **kwargs):
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        response.content = (
            b'<html><body><a href="/en">a</a><a href="/en/">a again</a></body></html>'
        )
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch) as mock_fetch:
        docs = web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/seed"],
            web_loader.CrawlConfig(max_depth=1),
        )

    fetched_urls = [call.args[0] for call in mock_fetch.call_args_list]
    assert fetched_urls.count("https://www.uni-trier.de/en") == 1
    assert len({d["id"] for d in docs}) == len(docs)


def test_crawl_web_documents_skips_excluded_urls():
    def fake_fetch(url, **kwargs):
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        response.content = b'<html><body><a href="/blocked">blocked</a></body></html>'
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch) as mock_fetch:
        web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/seed"],
            web_loader.CrawlConfig(max_depth=1, excluded_urls=["/blocked"]),
        )

    fetched_urls = [call.args[0] for call in mock_fetch.call_args_list]
    assert "https://www.uni-trier.de/blocked" not in fetched_urls


def test_crawl_web_documents_stops_recursing_past_max_depth():
    def fake_fetch(url, **kwargs):
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        response.content = b'<html><body><a href="/next">next</a></body></html>'
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch) as mock_fetch:
        web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/seed"],
            web_loader.CrawlConfig(max_depth=0),
        )

    assert mock_fetch.call_count == 1


def test_crawl_web_documents_respects_max_pages_safety_cap():
    def fake_fetch(url, **kwargs):
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        n = int(url.rsplit("/", 1)[-1]) if url.rsplit("/", 1)[-1].isdigit() else 0
        response.content = f'<html><body><a href="/{n + 1}">next</a></body></html>'.encode()
        return response

    with patch("src.ingestion.web_loader._fetch_url", side_effect=fake_fetch):
        docs = web_loader.crawl_web_documents(
            ["https://www.uni-trier.de/0"],
            web_loader.CrawlConfig(max_depth=100, max_pages=3),
        )

    assert len(docs) <= 3


def test_load_source_urls_reads_stop_at(tmp_path):
    config = tmp_path / "sources.yaml"
    config.write_text(
        "sources:\n"
        "  - url: https://example.com/prof\n"
        "    category: contact\n"
        "    stop_at: Publications\n"
    )

    assert web_loader.load_source_urls(config)[0].stop_at == "Publications"


def _fake_fetch_from(pages):
    def fake_fetch(url, **kwargs):
        response = Mock()
        response.raise_for_status = Mock()
        response.headers = {"content-type": "text/html"}
        response.content = pages[url]
        return response
    return fake_fetch


def test_a_seed_with_stop_at_is_cut_at_that_heading():
    # 2026-12-01: a professor's page ends in a long publication list whose co-author names
    # would answer questions about other people
    pages = {
        "https://www.uni-trier.de/prof": (
            b"<html><body><div id='content'><h1>Prof. Dr. A</h1><p>A is a full professor.</p>"
            b"<h2>Vita</h2><p>A studied in Munich.</p>"
            b"<h2>Publications</h2><p>Werner, Simon, et al. POV Learning.</p>"
            b"<a href='/paper'>paper</a></div></body></html>"
        ),
        "https://www.uni-trier.de/paper": b"<html><body>Paper page.</body></html>",
    }
    with patch("src.ingestion.web_loader._fetch_url", side_effect=_fake_fetch_from(pages)):
        docs = web_loader.crawl_web_documents(
            [web_loader.SourceConfig(url="https://www.uni-trier.de/prof", stop_at="Publications")],
            web_loader.CrawlConfig(max_depth=1, allowed_domains=["uni-trier.de"]),
        )

    assert [d["url"] for d in docs] == ["https://www.uni-trier.de/prof"]  # no link of the cut part
    doc = docs[0]
    assert "A studied in Munich." in doc["text"]
    for kept in (doc["text"], doc["html_bytes"].decode()):
        assert "Publications" not in kept and "Werner" not in kept


def test_a_seed_whose_stop_at_heading_is_missing_is_left_out():
    pages = {"https://www.uni-trier.de/prof": b"<html><body><h2>Vita</h2><p>Text.</p></body></html>"}
    with patch("src.ingestion.web_loader._fetch_url", side_effect=_fake_fetch_from(pages)):
        docs = web_loader.crawl_web_documents(
            [web_loader.SourceConfig(url="https://www.uni-trier.de/prof", stop_at="Publications")],
            web_loader.CrawlConfig(max_depth=0, allowed_domains=["uni-trier.de"]),
        )

    assert docs == []


def test_pages_without_stop_at_are_not_cut():
    pages = {"https://www.uni-trier.de/a": b"<html><body><h2>Publications</h2><p>List.</p></body></html>"}
    with patch("src.ingestion.web_loader._fetch_url", side_effect=_fake_fetch_from(pages)):
        docs = web_loader.crawl_web_documents(
            [web_loader.SourceConfig(url="https://www.uni-trier.de/a")],
            web_loader.CrawlConfig(max_depth=0, allowed_domains=["uni-trier.de"]),
        )

    assert "List." in docs[0]["text"]
