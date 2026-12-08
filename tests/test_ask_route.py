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


from src.api import rate_limit  # noqa: E402


def test_ask_returns_429_after_too_many_questions_from_one_address():
    client = TestClient(app)
    with patch.object(rate_limit.settings, "rate_limit_per_minute", 2), \
         patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        codes = [client.post("/api/ask", json={"query": "What is the answer?"}).status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    assert mock_answer.call_count == 2


def test_people_sharing_one_ip_address_each_get_their_own_limit():
    # a seminar on eduroam: one IP address, a different X-Client-ID per browser
    client = TestClient(app)
    with patch.object(rate_limit.settings, "rate_limit_per_minute", 1), \
         patch.object(rate_limit.settings, "rate_limit_per_ip_per_minute", 4), \
         patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()):
        def ask_as(client_id):
            return client.post("/api/ask", json={"query": "What is the answer?"},
                               headers={"X-Client-ID": client_id}).status_code

        codes = [ask_as("browser-aaaa"), ask_as("browser-bbbb"), ask_as("browser-aaaa"),
                 ask_as("browser-cccc"), ask_as("browser-dddd")]

    # a's second question is over a's own limit, but c still gets an answer; d is over the
    # limit of the IP address as a whole (4, a's refused question counts too)
    assert codes == [200, 200, 429, 200, 429]


def test_rate_limiter_counts_per_address_and_forgets_after_the_window():
    limiter = rate_limit.RateLimiter(window_s=60)
    assert limiter.allow("a", 2, now=0) and limiter.allow("a", 2, now=1)
    assert not limiter.allow("a", 2, now=2)
    assert limiter.allow("b", 2, now=2)
    assert limiter.allow("a", 2, now=61)


from src.retrieval.rewrite import with_programme_coordinator  # noqa: E402


def test_coordinator_in_any_spelling_asks_for_the_nlp_programme_co_ordinator():
    # 2026-11-24 "who is cordinator" got no answer (distance 0.619; with this wording 0.296)
    for query in ["who is cordinator", "Who is the coordinator?", "who is the co-ordinator",
                  "who is the programme coordinator", "Who is the program coordinater?"]:
        rewritten = with_programme_coordinator(query)
        assert "Natural Language Processing programme co-ordinator" in rewritten, rewritten
    # the programme is already named: it is not added a second time
    assert with_programme_coordinator("who is the NLP coordinator?") == "who is the NLP programme co-ordinator?"
    # nothing else changes
    assert with_programme_coordinator("How can I apply?") == "How can I apply?"
    assert with_programme_coordinator("Who coordinates the exams?") == "Who coordinates the exams?"



from src.retrieval.rewrite import with_credit_point_terms, with_named_programme  # noqa: E402


def test_generic_references_to_the_programme_name_the_nlp_programme():
    # 2026-11-24 "How many ECTS do I need for the degree?" was answered for Geoinformatics
    assert with_named_programme("How many ECTS do I need for the degree?") == (
        "How many ECTS do I need for the Natural Language Processing master's degree?")
    assert with_named_programme("How long is the programme?") == (
        "How long is the Natural Language Processing master's programme?")
    # a programme is already named, or another one: unchanged
    for query in ["How long is the Natural Language Processing programme?", "Is the Data Science programme in English?",
                  "How long is the master's thesis?", "How can I apply?"]:
        assert with_named_programme(query) == query


def test_ects_is_searched_together_with_lp_and_credit_points():
    assert with_credit_point_terms("How many ECTS do I need?") == "How many ECTS credit points (LP) do I need?"
    assert with_credit_point_terms("How many ECTS credits do I need?") == "How many ECTS credits do I need?"
    assert with_credit_point_terms("How can I apply?") == "How can I apply?"


def test_apply_to_the_programme_is_still_asked_as_the_general_question():
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        client.post("/api/ask", json={"query": "How can I apply to the programme?"})
    assert mock_answer.call_args.args[1] == "how to apply"


def test_the_ects_rewrite_is_only_used_for_the_search_not_shown_to_the_model():
    # 2026-11-30 given "How many ECTS credit points (LP) ...", the model answered "The available
    # sources do not include ECTS credit points among the accepted units"
    client = TestClient(app)
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.answer_question", return_value=_fake_answer()) as mock_answer:
        client.post("/api/ask", json={"query": "How many ECTS do I need for the degree?"})
    assert mock_answer.call_args.args[1] == (
        "How many ECTS do I need for the Natural Language Processing master's degree?")
    assert mock_answer.call_args.kwargs["search_query"] == (
        "How many ECTS credit points (LP) do I need for the Natural Language Processing master's degree?")


from src.retrieval.rewrite import with_study_advisor  # noqa: E402


def test_advisor_without_a_programme_asks_for_the_nlp_study_advisor():
    # 2026-11-30 "Who is advisor" got no name: the study advisory page was too far from the question
    for query in ["Who is advisor", "Who is the advisor?", "Who is my academic advisor?"]:
        assert "the study advisor of the Natural Language Processing programme" in with_study_advisor(query)
    for query in ["Who can be my thesis advisor?", "Who is the advisor for Data Science?",
                  "give me Natural Language Processing advisor", "Can I get advice on my application?"]:
        assert with_study_advisor(query) == query


from src.retrieval.rewrite import with_english_proficiency  # noqa: E402


def test_language_certificates_are_searched_as_the_proof_of_english_proficiency():
    # 2026-11-30 "What language certificates do you accept?" got the German courses, UNIcert and DSH
    assert "proof of English language proficiency" in with_english_proficiency("What language certificates do you accept?")
    for query in ["Which English tests are accepted?", "Do I need a German language certificate?",
                  "Can I take German courses at the Language Center?"]:
        assert with_english_proficiency(query) == query
