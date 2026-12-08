import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import augment_email_qa as aug  # noqa: E402


class FakeLLM:
    """Answers the decomposition and paraphrase prompts with canned JSON."""

    model = "fake"
    api_base = "http://fake"

    def __init__(self, decomposition: dict, variants: list[dict], general: dict | None = None, page: int = 0):
        self.decomposition, self.variants, self.calls = decomposition, variants, []
        self.general, self.page = general or {}, page  # general: dated sentence -> edited sentence

    def chat(self, system, user, *, temperature, max_tokens=1500):
        self.calls.append(system)
        if system == aug.DECOMPOSE_SYSTEM:
            return "Here you go:\n```json\n" + json.dumps(self.decomposition) + "\n```"
        if system == aug.GENERALIZE_SYSTEM:
            return json.dumps({"sentence": self.general.get(user.split("Sentence:\n", 1)[1], "")})
        if system == aug.LINK_SYSTEM:
            return json.dumps({"page": self.page})
        return json.dumps({"variants": self.variants})


EMAIL = {
    "id": "email-x", "row": 2, "subject": "Thesis",
    "email": "How do I register my thesis? Is there a template?",
    "response": "You can register via PORTA.\nUse this template: https://example.org/t.pdf\nGood luck.",
}


def test_categories_match_ingest_script():
    source = (Path(__file__).resolve().parent.parent / "scripts" / "ingest_manual_qa.py").read_text()
    for category in aug.VALID_CATEGORIES:
        assert f'"{category}"' in source


@pytest.mark.parametrize("text, absent, present", [
    ("Dear Dr. Schmidt,\nMy name is Jane Doe and I applied.", ["Schmidt", "Jane", "Doe"], ["I applied", "PERSON"]),
    ("Sehr geehrtes Team, ich habe eine Frage zur Bewerbung.", ["Sehr geehrtes"], ["ich habe eine Frage"]),
    ("Write to me at jane.doe@gmail.com or call +49 151 2345 6789.", ["gmail", "2345"], ["EMAIL", "PHONE"]),
    ("Contact admission@uni-trier.de, my ID is 1234567.", ["1234567"], ["admission@uni-trier.de", "NUMBER"]),
    ("The exam is on 06.10.2026 for the semester 2026/27.", [], ["06.10.2026", "2026/27"]),
])
def test_redact(text, absent, present):
    result = aug.redact(text)
    for value in absent:
        assert value not in result
    for value in present:
        assert value in result


def test_redact_strips_signature_but_keeps_mid_email_thanks():
    text = ("Thank you for your help.\n" + "I have a question about modules. " * 10 +
            "\nWhen does it start?\n\nBest regards,\nJane Doe\nStudent ID 7654321")
    result = aug.redact(text)
    assert result.startswith("Thank you for your help.")
    assert "When does it start?" in result
    assert "Jane" not in result and "regards" not in result


def test_redact_keeps_staff_names_in_replies():
    assert "Dr. Simon Werner" in aug.redact("Please contact Dr. Simon Werner.", keep_titled_names=True)


def test_split_is_reproducible_and_disjoint():
    emails = [{"id": f"email-{i}"} for i in range(20)]
    train, test = aug.split(emails, 5, seed=1)
    assert len(test) == 5 and len(train) == 15
    assert not {e["id"] for e in train} & {e["id"] for e in test}
    # the same emails are held out whatever the row order in the sheet
    assert {e["id"] for e in aug.split(list(reversed(emails)), 5, seed=1)[1]} == {e["id"] for e in test}
    assert aug.split(emails, 0, seed=1) == (emails, [])


def test_parse_json_object_handles_prose_fences_and_braces_in_strings():
    assert aug.parse_json_object('Sure! ```json\n{"a": "x}y", "b": [1]}\n``` done') == {"a": "x}y", "b": [1]}
    assert aug.parse_json_object("no json here") is None


def test_verbatim_answer():
    response = "You can register via PORTA.\nUse this template: https://example.org/t.pdf"
    assert aug.verbatim_answer("You can register via PORTA.", response) == "You can register via PORTA."
    # an invented sentence is dropped, the copied one kept
    assert aug.verbatim_answer("You can register via PORTA. It is free.", response) == "You can register via PORTA."
    assert aug.verbatim_answer("Registration is done by email.", response) is None


def test_decompose_keeps_only_verbatim_answers_and_valid_categories():
    llm = FakeLLM({"items": [
        {"question": "How do I register my thesis?", "answer": "You can register via PORTA.",
         "category": "research", "time_sensitive": False},
        {"question": "Is there a thesis template?", "answer": "Use this template: https://example.org/t.pdf",
         "category": "nonsense", "time_sensitive": True},
        {"question": "Who supervises?", "answer": "Professor X supervises all theses.", "category": "research"},
    ]}, [])
    items, rejected = aug.decompose(llm, EMAIL)
    assert rejected == 1
    assert [i["category"] for i in items] == ["research", "general"]
    # decided by rule, not by the model's flag: neither answer names a date
    assert [i["time_sensitive"] for i in items] == [False, False]


@pytest.mark.parametrize("text, dated", [
    ("The exam takes place in February 2027.", True),
    ("Registration closes on 06.10.2026.", True),
    ("The deadline is 15 July.", True),
    ("It starts on October 6th.", True),
    ("Apply for WS 26/27 now.", True),
    ("The offer is valid until the winter semester 26-27.", True),
    ("Registration starts a few weeks before the exam.", False),
    ("The module is offered only in the winter semester.", False),
    ("See https://www.uni-trier.de/index.php?id=62798&L=2 for details.", False),
    ("You can take 5 modules.", False),
    # the re-registration periods are the same every year: not dated
    ("15th March would be the deadline for summer semester.", False),
    ("Re-registration runs from 15 June until 15 September.", False),
    ("Re-registration: 15 January - 15 March", False),
    ("15 March 2027 is the deadline.", True),
    ("The deadline is 16 March.", True),
])
def test_has_specific_date(text, dated):
    assert aug.has_specific_date(text) is dated


def test_load_allowed_links_only_university_urls(tmp_path):
    sources = tmp_path / "sources.yaml"
    sources.write_text(yaml.safe_dump({"sources": [
        {"url": "https://www.uni-trier.de/a", "label": "A", "category": "admission"},
        {"url": "https://www.uni-trier.de/advice", "label": "Advice", "category": "contact", "default_contact": True},
        {"url": "https://example.com/x", "label": "Elsewhere"},
    ]}))
    links, default = aug.load_allowed_links(["See https://tcdh.uni-trier.de/b. Or https://evil.example/c"], sources)
    assert links == {"https://www.uni-trier.de/a": "A", "https://www.uni-trier.de/advice": "Advice",
                     "https://tcdh.uni-trier.de/b": "https://tcdh.uni-trier.de/b",
                     aug.RE_REGISTRATION_URL: "Re-registration periods for the winter and summer semester"}
    assert default == "https://www.uni-trier.de/advice"


LINKS = {"https://www.uni-trier.de/exams": "Examination information",
         "https://www.uni-trier.de/deadlines": "https://www.uni-trier.de/deadlines"}


def test_generalize_uses_the_reply_link_and_keeps_undated_sentences():
    llm = FakeLLM({}, [], general={"The exam takes place in February 2027 (on site).":
                                   "The exam takes place in February (on site)."})
    result = aug.Generalizer(llm, LINKS, None).generalize(
        "When is the exam?", "Lectures are online.\nThe exam takes place in February 2027 (on site).",
        "Details: https://www.uni-trier.de/exams.")
    assert result["date_link"] == "https://www.uni-trier.de/exams"
    assert result["answer"] == ("Lectures are online.\nThe exam takes place in February (on site).\n\n"
                                "For the current dates, please check: https://www.uni-trier.de/exams")
    assert result["original_answer"].endswith("February 2027 (on site).")
    assert result["date_sentences"] == {"sentences_edited": 1}
    assert aug.LINK_SYSTEM not in llm.calls  # the reply had a link, no need to ask


def test_generalize_lets_the_model_pick_only_from_allowed_links():
    llm = FakeLLM({}, [], page=2)
    result = aug.Generalizer(llm, LINKS, "https://www.uni-trier.de/advice").generalize(
        "When can I register?", "Registration opens on 1 September.")
    assert result["date_link"] == "https://www.uni-trier.de/deadlines"
    assert result["answer"].startswith("The exact dates are announced for each semester.")
    llm.page = 99  # out of range -> the default contact page
    assert aug.Generalizer(llm, LINKS, "https://www.uni-trier.de/advice").choose_link("q") == \
        "https://www.uni-trier.de/advice"


@pytest.mark.parametrize("sentence, edited, kept", [
    # only the date removed, "the" added: kept
    ("The deadline for Winter Semester 2026/27 has passed.", "The deadline for the winter semester has passed.",
     True),
    # an invented fact ("a few weeks before the semester"): dropped
    ("It closed on 31 May 2026.", "It closed a few weeks before the semester.", False),
    # the model left a date in: dropped
    ("It closed on 31 May 2026.", "It closed in May 2026.", False),
    # nothing useful left without the date: dropped
    ("15th March would be the deadline for summer semester.", "", False),
    # a fragment without its subject: dropped
    ("15th March would be the deadline for summer semester.", "would be the deadline for the summer semester.",
     False),
])
def test_remove_date_only_accepts_deletions(sentence, edited, kept):
    llm = FakeLLM({}, [], general={sentence: edited})
    assert aug.Generalizer(llm, LINKS, None).remove_date(sentence) == (edited if kept else None)


def test_rewrite_never_touches_undated_sentences():
    answer = "The application is online.\nApply by 15 July 2026. Late applications are not accepted."
    llm = FakeLLM({}, [], general={"Apply by 15 July 2026.": "Apply a few weeks early."})
    text, counts = aug.Generalizer(llm, LINKS, None).rewrite(answer)
    assert text == "The application is online.\nLate applications are not accepted."
    assert counts == {"sentences_dropped": 1}


def test_augment_email_generalizes_dated_answers_for_every_variant():
    email = {**EMAIL, "response": "The thesis can be registered from 1 March 2027 via PORTA."}
    llm = FakeLLM(
        {"items": [{"question": "When can I register my thesis?", "category": "research",
                    "answer": "The thesis can be registered from 1 March 2027 via PORTA."}]},
        [{"style": "german", "text": "Ab wann kann ich meine Abschlussarbeit anmelden?"}],
        general={"The thesis can be registered from 1 March 2027 via PORTA.": "The thesis can be registered via PORTA."},
        page=1,
    )
    entries, stats = aug.augment_email(llm, email, 1, 0.8, 1, aug.Generalizer(llm, LINKS, None))
    assert stats["answers_generalized"] == 1
    assert len(entries) == 2
    for entry in entries:
        assert entry["time_sensitive"] is True
        assert not aug.has_specific_date(entry["answer"])
        assert entry["date_link"] == "https://www.uni-trier.de/exams"
        assert entry["original_answer"].startswith("The thesis can be registered from 1 March 2027")


def test_filter_variants_drops_duplicates_and_bad_lengths():
    original = "How do I register my thesis?"
    variants = [
        {"style": "short_chat", "text": "thesis registration?"},
        {"style": "formal_email", "text": "How do I register my thesis?"},
        {"style": "other", "text": "How do I register my thesis ?"},
        {"style": "other", "text": "hi"},
        {"style": "german", "text": "Wie melde ich meine Abschlussarbeit an?"},
    ]
    kept, reasons = aug.filter_variants(original, variants)
    assert [v["style"] for v in kept] == ["short_chat", "german"]
    assert reasons == {"duplicate": 1, "near_duplicate": 1, "length": 1}


def test_augment_email_and_outputs(tmp_path):
    llm = FakeLLM(
        {"items": [{"question": "How do I register my thesis?", "answer": "You can register via PORTA.",
                    "category": "research", "time_sensitive": False}]},
        [{"style": "german", "text": "Wie melde ich meine Abschlussarbeit an?"},
         {"style": "short_chat", "text": "thesis registration how?"}],
    )
    entries, stats = aug.augment_email(llm, EMAIL, n_variants=2, temperature=0.8, seed=1)
    assert stats["questions"] == 1
    assert [e["id"] for e in entries] == ["email-x-q0", "email-x-q0-v0", "email-x-q0-v1"]
    assert all(e["answer"] == "You can register via PORTA." for e in entries)
    assert entries[1]["variant_of"] == "email-x-q0"

    aug.write_outputs(tmp_path, entries, [EMAIL], {"ok": True})
    written = yaml.safe_load((tmp_path / "train_qa.yaml").read_text(encoding="utf-8"))
    assert all({"id", "category", "question", "answer"} <= set(e) for e in written)
    assert (tmp_path / "test_questions.csv").read_text(encoding="utf-8").startswith("id,query")
    assert yaml.safe_load((tmp_path / "test_emails.yaml").read_text())[0]["answer"] == EMAIL["response"]


def test_zero_variants_makes_no_paraphrase_call():
    llm = FakeLLM({"items": [{"question": "How do I register my thesis?", "answer": "You can register via PORTA.",
                              "category": "research"}]}, [])
    entries, _ = aug.augment_email(llm, EMAIL, n_variants=0, temperature=0.8, seed=1)
    assert len(entries) == 1 and llm.calls == [aug.DECOMPOSE_SYSTEM]


def test_llm_client_caches_replies(tmp_path, monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "{\"ok\": 1}"}}]}

    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: calls.append(k) or Response())
    client = aug.LLMClient("http://x/v1", "key", "m", cache_dir=tmp_path)
    assert client.chat("s", "u", temperature=0) == "{\"ok\": 1}"
    assert client.chat("s", "u", temperature=0) == "{\"ok\": 1}"
    assert len(calls) == 1


@pytest.mark.parametrize("text, expected", [
    ("15th March would be the deadline for summer semester.", True),
    ("You have to do the re-registration at the beginning of each semester.", True),
    ("Please re-register via PORTA.", True),
    ("Die Rückmeldung erfolgt über PORTA.", True),
    ("Register for the exam via PORTA.", False),
    ("The deadline is 16 March.", False),
])
def test_mentions_semester_period(text, expected):
    assert aug.mentions_semester_period(text) is expected


def test_choose_link_prefers_the_re_registration_page():
    llm = FakeLLM({}, [], page=1)
    link = aug.Generalizer(llm, LINKS, None).choose_link(
        "When must I re-register?", "Re-register by 1 March 2027.", "See https://www.uni-trier.de/exams.")
    assert link == aug.RE_REGISTRATION_URL
    assert llm.calls == []


def test_undated_re_registration_answer_is_kept_verbatim_with_the_link():
    answer = "You will have to do the re-registration. 15th March would be the deadline for summer semester."
    email = {**EMAIL, "response": answer}
    llm = FakeLLM({"items": [{"question": "When do I re-register?", "answer": answer, "category": "admission"}]}, [])
    entries, stats = aug.augment_email(llm, email, 0, 0.8, 1, aug.Generalizer(llm, LINKS, None))
    assert entries[0]["answer"] == f"{answer}\n\nThe re-registration periods are listed here: {aug.RE_REGISTRATION_URL}"
    assert entries[0]["time_sensitive"] is False and "original_answer" not in entries[0]
    assert entries[0]["date_link"] == aug.RE_REGISTRATION_URL
    assert stats["answers_with_re_registration_link"] == 1
    assert aug.GENERALIZE_SYSTEM not in llm.calls


def test_add_period_link_does_not_repeat_a_link_already_there():
    answer = f"See {aug.RE_REGISTRATION_URL} for the periods."
    assert aug.Generalizer.add_period_link(answer)["answer"] == answer


class ChatFakeLLM(FakeLLM):
    def __init__(self, decomposition, variants, chat):
        super().__init__(decomposition, variants)
        self.chat_variants = chat

    def chat(self, system, user, *, temperature, max_tokens=1500):
        if system == aug.CHAT_SYSTEM:
            self.calls.append(system)
            return json.dumps({"variants": self.chat_variants})
        return super().chat(system, user, temperature=temperature, max_tokens=max_tokens)


def test_add_typos_is_deterministic_lowercase_and_changes_long_words_only():
    import random
    text = "When is the APPLICATION deadline for the Winter semester?"
    first = aug.add_typos(text, random.Random(1))
    assert first == aug.add_typos(text, random.Random(1))
    assert first == first.lower() and "," not in first
    assert first != text.lower().rstrip("?")
    # short words are never touched
    assert set(first.split()) >= {"is", "the", "for"}


def test_chat_variants_are_short_deduplicated_and_get_typo_copies():
    llm = ChatFakeLLM(
        {"items": [{"question": "How do I register my thesis?", "answer": "You can register via PORTA.",
                    "category": "research"}]},
        [],
        [{"style": "keywords", "text": "thesis registration"},
         {"style": "typos", "text": "how registr thesis"},
         {"style": "abbreviations", "text": "thesis reg msc pls"},
         {"style": "keywords", "text": "Thesis registration"},   # duplicate (case)
         {"style": "grammar", "text": "how i can register the thesis for my master degree in the university please tell me"},
         {"style": "nonsense", "text": "thesis porta?"}],
    )
    entries, stats = aug.augment_email(llm, EMAIL, 0, 0.8, 1, None, n_chat=3, n_auto_typos=2)
    chat = [e for e in entries if e["style"].startswith("chat_")]
    assert [e["style"] for e in chat[:4]] == ["chat_keywords", "chat_typos", "chat_abbreviations", "chat_other"]
    assert all(len(e["question"].split()) <= aug.MAX_CHAT_WORDS for e in chat)
    # typo copies survive although they are near-duplicates of their source
    assert 1 <= sum(e["style"] == "chat_auto_typos" for e in chat) <= 2
    assert all(e["answer"] == "You can register via PORTA." and e["variant_of"] == "email-x-q0" for e in chat)
    assert stats["variants_dropped_chat_duplicate"] == 1 and stats["variants_dropped_chat_length"] == 1
    assert len({e["question"].lower() for e in chat}) == len(chat)


def test_no_chat_call_when_chat_variants_are_off():
    llm = ChatFakeLLM({"items": [{"question": "How do I register my thesis?", "answer": "You can register via PORTA.",
                                  "category": "research"}]}, [], [])
    aug.augment_email(llm, EMAIL, 0, 0.8, 1, None, n_chat=0, n_auto_typos=0)
    assert aug.CHAT_SYSTEM not in llm.calls


def test_chat_pairs_are_read_from_a_reply_with_broken_json():
    class Broken:
        def chat(self, system, user, *, temperature, max_tokens=1500):
            return ('{"variants": [{"style": "keywords", "text": "research case study summer winter"}, '
                    '{"style": "abbreviations", "text": "rcs ws ss u?", {"style": "typos", "text": "reseach case studi"}]}')
    variants = aug.chat_paraphrase(Broken(), "When is the Research Case Study offered?", ["keywords"], 0.8)
    assert [v["text"] for v in variants] == ["research case study summer winter", "rcs ws ss u?", "reseach case studi"]
    assert [v["style"] for v in variants] == ["chat_keywords", "chat_abbreviations", "chat_typos"]


def test_augmented_paraphrases_share_one_dedupe_key_when_ingested():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.ingest_manual_qa import build_chunk
    base = {"id": "email-x-q0", "category": "research", "question": "How do I register my thesis?",
            "answer": "Via PORTA.", "augmented": True, "variant_of": None}
    para = {**base, "id": "email-x-q0-c1", "question": "thesis reg how", "variant_of": "email-x-q0"}
    curated = {"id": "7", "category": "research", "question": "q", "answer": "a"}
    assert build_chunk(base)[2]["dedupe_key"] == build_chunk(para)[2]["dedupe_key"] == "manual-qa:email-x-q0"
    assert build_chunk(para)[1] == "Q: thesis reg how\nA: Via PORTA."
    assert "dedupe_key" not in build_chunk(curated)[2]


def test_answer_saying_a_deadline_already_passed_is_stale():
    assert aug.says_already_passed("the deadline for the winter semester has already passed - it closed in May")
    assert aug.says_already_passed("The application period is already over.")
    assert not aug.says_already_passed("The deadline is May 31st.")
    assert not aug.says_already_passed("Once you have passed the exam, you get 10 credit points.")
