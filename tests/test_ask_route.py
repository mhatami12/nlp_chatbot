from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from main import app
from src.retrieval.retrieval import AnswerResult
from src.api.schemas import SourceHit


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

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.ensure_ingested") as mock_ensure, \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        response = client.post("/api/ask", json={"query": "What is the answer?"})

    assert response.status_code == 200
    mock_ensure.assert_called_once()
    assert mock_ensure.call_args[0][0] is fake_collection
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/a"
    assert body["primary_source"]["title"] == "https://example.com/a"


def test_ask_skips_ingestion_work_when_knowledge_base_already_up_to_date():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None) as mock_ensure, \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        response = client.post("/api/ask", json={"query": "What is the answer?"})

    assert response.status_code == 200
    mock_ensure.assert_called_once()
    mock_answer.assert_called_once()


def test_ask_prefers_primary_source_that_best_matches_question():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_fee_answer()):
        response = client.post("/api/ask", json={"query": "How much is the admission fee?"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/fee"
    assert body["primary_source"]["category"] == "tuition"


def test_ask_returns_503_when_automatic_ingestion_finds_no_resources():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.ensure_ingested", side_effect=FileNotFoundError("no sources")):
        response = client.post("/api/ask", json={"query": "What is the answer?"})

    assert response.status_code == 503


def test_ingest_endpoint_no_longer_exists():
    client = TestClient(app)
    response = client.post("/ingest")
    assert response.status_code in {404, 405}


def test_ask_handles_gpa_conversion_without_retrieval_pipeline():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.ensure_ingested") as mock_ensure, \
         patch("src.api.routes.ask.answer_question") as mock_answer:
        response = client.post("/api/ask", json={"query": "Convert 3.5/4.0 GPA to German GPA"})

    assert response.status_code == 200
    body = response.json()
    assert "approximately 1.75" in body["answer"]
    assert body["categories_used"] == ["calculator"]
    assert body["sources"] == []
    assert body["primary_source"] is None
    mock_ensure.assert_not_called()
    mock_answer.assert_not_called()


def test_ask_links_the_source_the_answer_came_from_not_just_the_top_ranked_chunk():
    # Observed 2026-10-06: the FAQ chunk was rank #1, but the answer came from the
    # study-plan chunk, and the FAQ page was shown as the link.
    result = AnswerResult(
        answer="Applied Linguistics (P) is usually offered in the winter semester (Wi).",
        prompt="prompt",
        sources=[
            # the two generic chunks share "offered", "winter", "semester" with the answer -
            # with unweighted word overlap they tied with the study plan and won on rank
            SourceHit(text="For German taught programs: application period starts usually in the beginning of May "
                           "for the start of studies in the winter semester. Courses are offered in English.",
                      source="https://example.com/faq", url="https://example.com/faq", distance=2.0),
            SourceHit(text="We strongly recommend to start in the winter semester. In the winter semester most "
                           "introductory courses are offered.",
                      source="https://example.com/start", url="https://example.com/start", distance=1.5),
            SourceHit(text="Applied Linguistics (P)\nModule code: MA2ELI3005\nSem.: Wi\nCP: 10\n"
                           "Natural Language Processing | Study plan | Start in winter term",
                      source="https://example.com/study-plan.pdf", url="https://example.com/study-plan.pdf",
                      distance=1.0),
        ],
        categories_used=[],
    )
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=result):
        response = client.post("/api/ask", json={"query": "In which semester is Applied Linguistics usually offered?"})

    assert response.json()["primary_source"]["url"] == "https://example.com/study-plan.pdf"



def test_multipart_answer_has_no_chip_for_the_whole_answer():
    # every item of a multi-part answer carries its own "Source:" line; the extra chip under
    # the whole answer pointed at whichever item scored best (the German course PDF)
    result = AnswerResult(
        answer="1. Credits\n5 ECTS\nSource: https://example.com/a.pdf",
        prompt="prompt",
        sources=[SourceHit(text="5 ECTS", source="https://example.com/a.pdf", url="https://example.com/a.pdf",
                           distance=1.0)],
        multipart=True,
    )
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested"), \
         patch("src.api.routes.ask.answer_question", return_value=result):
        response = client.post("/api/ask", json={"query": "1. How many credits? 2. When?"})
    assert response.status_code == 200
    assert response.json()["source"] is None and response.json()["primary_source"] is None


def test_not_covered_answer_has_no_chip():
    # nothing covered: the reply is only the not-covered sentence + the admission office
    # e-mail; a source chip under it would point at a page that did not answer the question
    from src.retrieval.multipart import NOTHING_COVERED_TEXT

    result = AnswerResult(
        answer=NOTHING_COVERED_TEXT,
        prompt="prompt",
        sources=[SourceHit(text="unrelated", source="https://example.com/a", url="https://example.com/a",
                           distance=1.0)],
    )
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested"), \
         patch("src.api.routes.ask.answer_question", return_value=result):
        response = client.post("/api/ask", json={"query": "Can I bring my dog to the exam?"})
    assert response.status_code == 200
    assert response.json()["answer"].endswith("Admission Office: admission@uni-trier.de")
    assert response.json()["source"] is None and response.json()["primary_source"] is None


def _two_page_answer():
    return AnswerResult(
        answer=("The application period for the winter term is May 1st to May 31st. "
                "Upload your Bachelor transcript and your English certificate in the portal."),
        prompt="prompt",
        sources=[
            SourceHit(text="Application period for the winter term: May 1st to May 31st.",
                      source="Application", url="https://example.com/application", distance=4.0, category="admission"),
            SourceHit(text="Upload your Bachelor transcript and your English certificate in the portal.",
                      source="FAQ", url="https://example.com/faq", distance=3.0, category="admission"),
        ],
        categories_used=["admission"],
    )


def test_ask_cites_every_page_the_answer_comes_from():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_two_page_answer()):
        response = client.post("/api/ask", json={"query": "When can I apply and what do I upload?"})

    body = response.json()
    # primary_source (the page holding most of the answer) first, then the other page
    assert [s["url"] for s in body["cited_sources"]] == ["https://example.com/faq", "https://example.com/application"]
    assert body["cited_sources"][0] == body["primary_source"]



def test_ask_single_page_answer_has_one_cited_source():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        body = client.post("/api/ask", json={"query": "What is the answer?"}).json()
    assert [s["url"] for s in body["cited_sources"]] == ["https://example.com/a"]


from tests.test_attachments import make_pdf  # noqa: E402


def test_ask_attachment_passes_the_pdf_text_to_answer_question():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        response = client.post(
            "/api/ask/attachment",
            data={"query": "Can I apply with this degree?"},
            files=[("files", ("transcript.pdf", make_pdf("Bachelor of Arts, final grade 1.7"), "application/pdf")),
                   ("files", ("cv.pdf", make_pdf("Two years as a translator"), "application/pdf"))],
        )

    assert response.status_code == 200
    assert response.json()["attachments_used"] == ["transcript.pdf", "cv.pdf"]
    text = mock_answer.call_args.kwargs["attachment_text"]
    assert "[transcript.pdf]" in text and "final grade 1.7" in text
    assert "[cv.pdf]" in text and "Two years as a translator" in text


def test_ask_attachment_rejects_a_non_pdf_with_the_reason():
    client = TestClient(app)
    with patch("src.api.routes.ask.answer_question") as mock_answer:
        response = client.post(
            "/api/ask/attachment",
            data={"query": "Can I apply?"},
            files=[("files", ("photo.png", b"\x89PNG", "image/png"))],
        )
    assert response.status_code == 400
    assert response.json()["detail"] == "photo.png: Only PDF attachments are supported."
    mock_answer.assert_not_called()


def test_ask_attachment_rejects_more_files_than_allowed():
    client = TestClient(app)
    pdf = make_pdf("text")
    with patch("src.api.routes.ask.answer_question") as mock_answer:
        response = client.post(
            "/api/ask/attachment",
            data={"query": "Can I apply?"},
            files=[("files", (f"f{i}.pdf", pdf, "application/pdf")) for i in range(4)],
        )
    assert response.status_code == 400
    assert "up to 3" in response.json()["detail"]
    mock_answer.assert_not_called()


def test_ask_without_attachment_has_no_attachments_used():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        body = client.post("/api/ask", json={"query": "What is the answer?"}).json()
    assert body["attachments_used"] == []


def test_nothing_is_stored_and_there_is_no_history_api():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        response = client.post("/api/ask", json={"query": "What is the answer?"})
    assert response.status_code == 200
    assert "set-cookie" not in response.headers          # no device or session id any more
    for path in ("/api/history", "/api/sessions"):
        assert client.get(path).status_code == 404


from src.api.routes.ask import with_full_programme_name, without_programme_name  # noqa: E402
from src.config import settings  # noqa: E402


def test_apply_with_the_programme_name_is_asked_as_the_general_question():
    assert without_programme_name("How can I apply Natural language processing?") == "How can I apply?"
    assert without_programme_name("How can I apply for the NLP master?") == "How can I apply?"
    assert without_programme_name("How do I apply to the MSc Natural Language Processing programme?") == "How do I apply?"
    # the programme name elsewhere, or no "apply": unchanged
    assert without_programme_name("What modules does the NLP programme have?") == "What modules does the NLP programme have?"
    assert without_programme_name("How can I apply ?") == "How can I apply ?"


def test_nlp_is_written_out_so_every_spelling_is_asked_the_same_way():
    for query in ["How to apply NLP?", "How to apply nlp?", "How to apply Natural Language Processing?"]:
        assert with_full_programme_name(query) == "How to apply Natural Language Processing?"
        assert without_programme_name(with_full_programme_name(query)) == "How to apply?"
    assert with_full_programme_name("What modules does the M.Sc. NLP have?") == (
        "What modules does the M.Sc. Natural Language Processing have?")
    # only the word on its own
    assert with_full_programme_name("Is NLPX a course?") == "Is NLPX a course?"


def test_apply_for_the_programme_gets_the_general_answer_and_the_programme_page():
    client = TestClient(app)
    general = AnswerResult(
        answer="Register in PORTA and upload your application documents.",
        prompt="p",
        sources=[SourceHit(text="Register in PORTA and upload your application documents.",
                           source="Application", url="https://example.com/application", distance=4.0,
                           category="admission")],
        categories_used=["admission"],
    )
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=general) as mock_answer:
        body = client.post("/api/ask", json={"query": "How can I apply Natural language processing?"}).json()

    assert mock_answer.call_args.args[1] == "How can I apply?"
    assert body["question"] == "How can I apply Natural language processing?"
    assert [s["url"] for s in body["cited_sources"]] == ["https://example.com/application",
                                                         settings.programme_page_url]


def test_a_qa_entry_without_its_own_link_gets_no_chip():
    client = TestClient(app)
    qa_only = AnswerResult(
        answer="The application period for the winter term runs from May 1st to May 31st.",
        prompt="p",
        sources=[SourceHit(text="Q: What are the application deadlines?\nA: The application period for the "
                                "winter term runs from May 1st to May 31st.",
                           source="manual-qa:3", url="manual-qa:3", distance=5.0, category="admission")],
        categories_used=["admission"],
    )
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested", return_value=None), \
         patch("src.api.routes.ask.answer_question", return_value=qa_only):
        body = client.post("/api/ask", json={"query": "What are the application deadlines?"}).json()
    assert body["primary_source"] is None and body["cited_sources"] == []


def test_query_longer_than_5000_chars_is_rejected():
    from fastapi.testclient import TestClient
    from main import app

    response = TestClient(app).post("/api/ask", json={"query": "a" * 5001})
    assert response.status_code == 422


def test_attachment_query_longer_than_5000_chars_is_rejected():
    response = TestClient(app).post(
        "/api/ask/attachment",
        data={"query": "a" * 5001},
        files={"files": ("test.pdf", b"pdf", "application/pdf")},
    )
    assert response.status_code == 422


def test_sanitized_empty_query_is_rejected():
    response = TestClient(app).post("/api/ask", json={"query": "<script>ignored</script>"})
    assert response.status_code == 422


def test_a_question_without_words_never_reaches_retrieval():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection") as collection, \
         patch("src.api.routes.ask.answer_question") as answer:
        response = client.post("/api/ask", json={"query": "^^^^.--^-----"})
        attachment = client.post("/api/ask/attachment", data={"query": "^^^^.--^-----"},
                                 files=[("files", ("a.pdf", b"%PDF-1.4", "application/pdf"))])
    # rejected by the schema (422), before the endpoint runs
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"] == "Please write your question in words."
    assert attachment.status_code == 422
    assert attachment.json()["detail"][0]["msg"] == "Please write your question in words."
    collection.assert_not_called()
    answer.assert_not_called()
