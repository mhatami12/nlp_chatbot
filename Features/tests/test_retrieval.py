from app.schemas import SourceHit
from app.services.retrieval import _make_answer_more_robust, build_prompt


def test_build_prompt_requires_missing_information_when_context_is_incomplete():
    prompt = build_prompt(
        "How much is the admission fee?",
        [SourceHit(text="An evaluation fee applies.", source="https://example.com", distance=0.1)],
    )

    assert "do not guess" in prompt
    assert "do not specify the amount" in prompt


def test_amount_questions_fall_back_to_explicit_missing_amount_answer():
    answer = _make_answer_more_robust(
        "How much is the admission fee?",
        [SourceHit(text="An evaluation fee applies.", source="https://example.com", distance=0.1)],
        "The application is completed after you press submit.",
    )

    assert answer == "The available sources mention that a fee applies, but they do not specify the amount."


def test_amount_questions_keep_answers_when_context_contains_numeric_amount():
    answer = _make_answer_more_robust(
        "How much is the admission fee?",
        [SourceHit(text="The admission fee is 75 EUR.", source="https://example.com", distance=0.1)],
        "The admission fee is 75 EUR.",
    )

    assert answer == "The admission fee is 75 EUR."


def test_amount_questions_override_incorrect_missing_info_when_context_has_amount():
    answer = _make_answer_more_robust(
        "How much is the evaluation fee?",
        [
            SourceHit(
                text=(
                    "Evaluation fee for international students. "
                    "The University of Trier charges an evaluation fee of 70 Euro."
                ),
                source="https://www.uni-trier.de/example",
                distance=0.1,
            )
        ],
        "The available sources do not specify the amount.",
    )

    assert answer == "The available sources indicate an evaluation fee of 70 Euro."


def test_rank_and_select_hits_prioritizes_amount_chunk_for_fee_question():
    from app.services.retrieval import _rank_and_select_hits

    candidates = [
        SourceHit(
            text="General application instructions with no fee details.",
            source="https://example.com/apply",
            url="https://example.com/apply",
            distance=0.35,
            category="admission",
        ),
        SourceHit(
            text="The evaluation fee is 70 Euro for international applicants.",
            source="https://example.com/fee",
            url="https://example.com/fee",
            distance=0.48,
            category="tuition",
        ),
    ]

    # Even with k=1, the hit containing the actual amount should be selected
    selected = _rank_and_select_hits(candidates, "how much is the application fee?", k=1)
    assert len(selected) == 1
    assert "70 Euro" in selected[0].text
    assert selected[0].category == "tuition"


def test_rank_and_select_hits_preserves_distinct_urls():
    from app.services.retrieval import _rank_and_select_hits

    candidates = [
        SourceHit(
            text="Page A chunk 1",
            source="https://example.com/a",
            url="https://example.com/a",
            distance=0.1,
            category="admission",
        ),
        SourceHit(
            text="Page A chunk 2",
            source="https://example.com/a",
            url="https://example.com/a",
            distance=0.2,
            category="admission",
        ),
        SourceHit(
            text="Page B chunk 1",
            source="https://example.com/b",
            url="https://example.com/b",
            distance=0.3,
            category="admission",
        ),
    ]

    selected = _rank_and_select_hits(candidates, "what are the requirements?", k=2)
    assert len(selected) == 2
    assert selected[0].url == "https://example.com/a"
    assert selected[1].url == "https://example.com/b"


def test_attach_relevant_links_appends_email_source_link():
    from app.services.retrieval import _attach_relevant_links

    hits = [
        SourceHit(
            text="Please check our requirements online at https://www.uni-trier.de/nlp-info.",
            source="mailsAndResponses.xlsx",
            url="https://www.uni-trier.de/nlp-info",
            distance=0.15,
            category="email_faq",
        )
    ]
    answer = "You must fulfill two hard requirements for the NLP master."
    result = _attach_relevant_links(answer, hits)

    assert "Relevant links:" in result
    assert "https://www.uni-trier.de/nlp-info" in result
    assert "(from student advisor correspondence)" not in result
    assert "(" not in result and ")" not in result


def test_attach_relevant_links_does_not_duplicate_existing_links():
    from app.services.retrieval import _attach_relevant_links

    hits = [
        SourceHit(
            text="Please check https://www.uni-trier.de/nlp-info",
            source="mailsAndResponses.xlsx",
            url="https://www.uni-trier.de/nlp-info",
            distance=0.15,
            category="email_faq",
        )
    ]
    answer = "Refer to https://www.uni-trier.de/nlp-info for admission details."
    result = _attach_relevant_links(answer, hits)

    assert result == answer


def test_attach_relevant_links_falls_back_to_yaml_when_no_links_present():
    from app.services.retrieval import _attach_relevant_links

    hits = [
        SourceHit(
            text="General answer with no URL inside.",
            source="mailsAndResponses.xlsx",
            url="",
            distance=0.15,
            category="requirements",
        )
    ]
    answer = "You must prove English proficiency at level C1."
    result = _attach_relevant_links(
        answer,
        hits,
        question="What is the English proficiency requirement?",
        categories=["requirements"],
    )

    assert "Relevant links:" in result
    assert "proof-of-english-language-proficiency" in result
    assert "(" not in result and ")" not in result



