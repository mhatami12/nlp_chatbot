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


def test_ask_does_not_check_the_knowledge_base_on_every_question():
    # ensure_ingested() runs once at startup (main.lifespan -> check_knowledge_base); before every
    # question it took 0.7-2 s of each answer
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.ingestion.ingestion.ensure_ingested") as mock_ensure, \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        response = client.post("/api/ask", json={"query": "What is the answer?"})

    assert response.status_code == 200
    mock_ensure.assert_not_called()
    mock_answer.assert_called_once()
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/a"
    assert body["primary_source"]["title"] == "https://example.com/a"


def test_ask_prefers_primary_source_that_best_matches_question():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.answer_question", return_value=_fee_answer()):
        response = client.post("/api/ask", json={"query": "How much is the admission fee?"})

    assert response.status_code == 200
    body = response.json()
    assert body["primary_source"]["url"] == "https://example.com/fee"
    assert body["primary_source"]["category"] == "tuition"


def test_ingest_endpoint_no_longer_exists():
    client = TestClient(app)
    response = client.post("/ingest")
    assert response.status_code in {404, 405}


def test_ask_handles_gpa_conversion_without_retrieval_pipeline():
    client = TestClient(app)
    fake_collection = Mock()

    with patch("src.api.routes.ask.get_collection", return_value=fake_collection), \
         patch("src.api.routes.ask.answer_question") as mock_answer:
        response = client.post("/api/ask", json={"query": "Convert 3.5/4.0 GPA to German GPA"})

    assert response.status_code == 200
    body = response.json()
    assert "approximately 1.75" in body["answer"]
    assert body["categories_used"] == ["calculator"]
    assert body["sources"] == []
    assert body["primary_source"] is None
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
         patch("src.api.routes.ask.answer_question", return_value=result):
        response = client.post("/api/ask", json={"query": "Can I bring my dog to the exam?"})
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer.startswith(NOTHING_COVERED_TEXT)
    assert "Admission Office: admission@uni-trier.de" in answer
    # the default contact from data_sources.yaml is added under the not-covered text
    assert "Dr. Simon Werner" in answer
    assert answer.endswith("studienangebot/studienberatung")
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
         patch("src.api.routes.ask.answer_question", return_value=_two_page_answer()):
        response = client.post("/api/ask", json={"query": "When can I apply and what do I upload?"})

    body = response.json()
    # primary_source (the page holding most of the answer) first, then the other page
    assert [s["url"] for s in body["cited_sources"]] == ["https://example.com/faq", "https://example.com/application"]
    assert body["cited_sources"][0] == body["primary_source"]


def test_ask_single_page_answer_has_one_cited_source():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        body = client.post("/api/ask", json={"query": "What is the answer?"}).json()
    assert [s["url"] for s in body["cited_sources"]] == ["https://example.com/a"]


def test_nothing_is_stored_and_there_is_no_history_api():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        response = client.post("/api/ask", json={"query": "What is the answer?"})
    assert response.status_code == 200
    assert "set-cookie" not in response.headers          # no device or session id any more
    for path in ("/api/history", "/api/sessions"):
        assert client.get(path).status_code == 404


from src.retrieval.rewrite import with_full_programme_name, without_programme_name  # noqa: E402
from src.config import settings  # noqa: E402


def test_apply_with_the_programme_name_is_asked_as_the_general_question():
    assert without_programme_name("How can I apply Natural language processing?") == "How can I apply?"
    assert without_programme_name("How can I apply for the NLP master?") == "How can I apply?"
    assert without_programme_name("How do I apply to the MSc Natural Language Processing programme?") == "How do I apply?"
    # the programme name elsewhere, or no "apply": unchanged
    assert without_programme_name("What modules does the NLP programme have?") == "What modules does the NLP programme have?"
    assert without_programme_name("How can I apply ?") == "How can I apply ?"


def test_every_way_of_asking_only_how_to_apply_is_the_same_question():
    # 2026-12-07: the wordings got different chunks and answers; "how to apply" gave the most complete one
    from src.retrieval.rewrite import HOW_TO_APPLY, as_the_apply_question
    for query in ["How can I apply?", "how to apply", "how to apply.", "HOW TO APPLY", "how can i apply",
                  "How do I apply?", "where can I apply"]:
        assert as_the_apply_question(query) == HOW_TO_APPLY == "how to apply"
    for query in ["How to apply for NLP?", "how to apply for nlp.", "HOW TO APPLY FOR NLP"]:
        assert as_the_apply_question(without_programme_name(with_full_programme_name(query))) == HOW_TO_APPLY
    # more than "how do I apply": unchanged
    for query in ["How can I apply if my visa is late?", "What are the requirements?", "When can I apply?"]:
        assert as_the_apply_question(query) == query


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
         patch("src.api.routes.ask.answer_question", return_value=general) as mock_answer:
        body = client.post("/api/ask", json={"query": "How can I apply Natural language processing?"}).json()

    assert mock_answer.call_args.args[1] == "how to apply"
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
         patch("src.api.routes.ask.answer_question", return_value=qa_only):
        body = client.post("/api/ask", json={"query": "What are the application deadlines?"}).json()
    assert body["primary_source"] is None and body["cited_sources"] == []


def test_query_longer_than_1500_chars_is_rejected():
    from fastapi.testclient import TestClient
    from main import app

    response = TestClient(app).post("/api/ask", json={"query": "a" * 1501})
    assert response.status_code == 422


def test_sanitized_empty_query_is_rejected():
    response = TestClient(app).post("/api/ask", json={"query": "<script>ignored</script>"})
    assert response.status_code == 422


def test_a_question_without_words_never_reaches_retrieval():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection") as collection, \
         patch("src.api.routes.ask.answer_question") as answer:
        response = client.post("/api/ask", json={"query": "^^^^.--^-----"})
    # rejected by the schema (422), before the endpoint runs
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"] == "Please write your question in words."
    collection.assert_not_called()
    answer.assert_not_called()


def test_there_is_no_attachment_endpoint_and_no_attachments_used_field():
    client = TestClient(app)
    # no route any more: 404, or 405 from the static UI mount (it only answers GET)
    assert client.post("/api/ask/attachment", data={"query": "Can I apply?"}).status_code in (404, 405)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        body = client.post("/api/ask", json={"query": "What is the answer?"}).json()
    assert "attachments_used" not in body


def test_log_history_writes_one_line_per_message_and_cuts_long_answers(caplog):
    import logging
    from src.api.routes.ask import log_history
    with caplog.at_level(logging.INFO, logger="src.api.routes.ask"):
        log_history([{"role": "user", "text": "what is the deadline for re-registration?"},
                     {"role": "assistant", "text": "x " * 400}])
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == "Chat history: 2 earlier message(s)"
    assert lines[1] == "Chat history 1/2 user: 'what is the deadline for re-registration?'"
    assert lines[2].startswith("Chat history 2/2 assistant: 'x x") and lines[2].endswith(" ...'")


def test_log_history_without_history(caplog):
    import logging
    from src.api.routes.ask import log_history
    with caplog.at_level(logging.INFO, logger="src.api.routes.ask"):
        log_history([])
    assert [r.getMessage() for r in caplog.records] == ["Chat history: none (first question of the chat)"]


def test_english_requirements_are_asked_with_the_page_words():
    from src.api.routes.ask import ENGLISH_PROFICIENCY_TERMS, with_english_proficiency_terms
    assert with_english_proficiency_terms("what are the english requirements for Natural Language Processing") == (
        f"what are the {ENGLISH_PROFICIENCY_TERMS} for Natural Language Processing")
    assert with_english_proficiency_terms("Which English language tests do I need?") == (
        f"Which {ENGLISH_PROFICIENCY_TERMS} do I need?")


def test_english_rewrite_leaves_named_tests_and_other_questions():
    from src.api.routes.ask import with_english_proficiency_terms
    for q in ("Is a Duolingo English Test accepted?", "Is TOEFL accepted?",
              "Is the programme taught in English?", "What are the admission requirements?"):
        assert with_english_proficiency_terms(q) == q


def test_the_ip_and_the_client_id_of_every_question_are_logged(caplog):
    import logging

    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()), \
         caplog.at_level(logging.INFO, logger="src.api.rate_limit"):
        client.post("/api/ask", json={"query": "What is the answer?"}, headers={"X-Client-ID": "abcd1234ef"})
        client.post("/api/ask", json={"query": "What is the answer?"})
        client.post("/api/ask", json={"query": "What is the answer?"}, headers={"X-Client-ID": "bad id!"})

    assert [r.getMessage() for r in caplog.records if r.name == "src.api.rate_limit"] == [
        "Client: ip=testclient client_id=abcd1234ef",
        "Client: ip=testclient client_id=none",
        "Client: ip=testclient client_id=invalid",
    ]


def test_too_many_questions_from_one_browser_are_logged_with_its_ip_and_client_id(caplog, monkeypatch):
    import logging

    from src.config import settings
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()), \
         caplog.at_level(logging.INFO, logger="src.api.rate_limit"):
        statuses = [client.post("/api/ask", json={"query": "What is the answer?"},
                                headers={"X-Client-ID": "abcd1234ef"}).status_code for _ in range(3)]

    assert statuses == [200, 200, 429]
    warnings = [r.getMessage() for r in caplog.records
                if r.name == "src.api.rate_limit" and r.levelno == logging.WARNING]
    assert warnings == ["Too many questions (429): ip=testclient client_id=abcd1234ef sent more than 2 "
                        "within a minute (per browser limit)"]


def _answer_pointing_to_a_link(link):
    page = "https://example.com/programme"
    return AnswerResult(
        answer="Information for first-year students: available on the university website.",
        prompt="prompt",
        sources=[SourceHit(text=f"Programme page.\n- Information for first-year students ({link})",
                           source=page, url=page, distance=0.1)],
    )


def _head_returning(statuses):
    checked = []

    def head(url, **kwargs):
        checked.append(url)
        if isinstance(statuses[url], Exception):
            raise statuses[url]
        return Mock(status_code=statuses[url])
    return head, checked


def test_a_source_link_to_a_page_that_no_longer_exists_is_not_shown(monkeypatch):
    # a link only written in a source's text was never opened by the crawler (2026-12-14)
    from src.config import settings
    from src.services.link_check import reset_cache
    monkeypatch.setattr(settings, "check_source_links", True)
    reset_cache()
    gone = "https://example.com/moved-away"
    head, checked = _head_returning({gone: 404})
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_answer_pointing_to_a_link(gone)), \
         patch("src.services.link_check.requests.head", side_effect=head):
        body = client.post("/api/ask", json={"query": "Information for first-year students?"}).json()

    assert [c["url"] for c in body["cited_sources"]] == ["https://example.com/programme"]
    assert checked == [gone]          # the page in the knowledge base itself is not checked


def test_a_source_link_that_cannot_be_checked_is_kept(monkeypatch):
    import requests
    from src.config import settings
    from src.services.link_check import reset_cache
    monkeypatch.setattr(settings, "check_source_links", True)
    reset_cache()
    slow = "https://example.com/slow-server"
    head, _ = _head_returning({slow: requests.Timeout()})
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_answer_pointing_to_a_link(slow)), \
         patch("src.services.link_check.requests.head", side_effect=head):
        body = client.post("/api/ask", json={"query": "Information for first-year students?"}).json()

    assert slow in [c["url"] for c in body["cited_sources"]]


def test_a_link_check_is_reused_and_head_refused_falls_back_to_get(monkeypatch):
    from src.config import settings
    from src.services.link_check import gone_links, reset_cache
    monkeypatch.setattr(settings, "check_source_links", True)
    reset_cache()
    url = "https://example.com/no-head"
    head, checked = _head_returning({url: 405})
    with patch("src.services.link_check.requests.head", side_effect=head), \
         patch("src.services.link_check.requests.get", return_value=Mock(status_code=404)) as get:
        assert gone_links([url]) == {url}
        assert gone_links([url]) == {url}
    assert checked == [url] and get.call_count == 1      # checked once, then taken from the cache
