from src.ingestion import translation as tr

GERMAN = ("Studienberatung: Allgemeine Fragen zum MSc Natural Language Processing und zur Bewerbung "
          "beantwortet Dr. Simon Werner, Raum B 302, Tel. 0651 201-2274, werner@uni-trier.de")
ENGLISH = ("Study advisory: general questions about the MSc Natural Language Processing and the application "
           "are answered by Dr. Simon Werner, room B 302, phone 0651 201-2274, werner@uni-trier.de")


def test_is_german():
    assert tr.is_german(GERMAN)
    assert not tr.is_german(ENGLISH)
    assert not tr.is_german("PORTA")


def test_a_translation_may_not_invent_numbers_emails_or_urls():
    assert tr.is_faithful(GERMAN, ENGLISH)
    assert not tr.is_faithful(GERMAN, ENGLISH.replace("B 302", "B 303"))
    assert not tr.is_faithful(GERMAN, ENGLISH + " See https://example.org.")
    assert not tr.is_faithful(GERMAN, ENGLISH.replace("werner@", "simon.werner@"))
    assert not tr.is_faithful(GERMAN, "Study advisory.")      # implausibly short
    assert not tr.is_faithful(GERMAN, "")


def test_translate_uses_the_cache_and_checks_the_result(tmp_path):
    calls = []

    def chat(text):
        calls.append(text)
        return ENGLISH

    assert tr.translate(GERMAN, chat, tmp_path) == ENGLISH
    assert tr.translate(GERMAN, chat, tmp_path) == ENGLISH
    assert len(calls) == 1                                    # second time from the cache
    assert tr.translate(ENGLISH, chat, tmp_path) is None      # not German: no call
    assert tr.translate(GERMAN, lambda t: ENGLISH + " 999", tmp_path / "other") is None


def test_a_failing_model_leaves_the_chunk_without_companion(tmp_path):
    def broken(text):
        raise RuntimeError("vLLM down")
    assert tr.translate(GERMAN, broken, tmp_path) is None


def test_companions_get_their_own_id_and_point_to_the_original(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "CACHE_DIR", tmp_path)
    ids, texts, metas = tr.english_companions(
        ["page_s1_000", "page_s1_001"], [GERMAN, ENGLISH], [{"url": "u", "category": "contact"}] * 2,
        chat=lambda t: ENGLISH)
    assert ids == ["page_s1_000_en"]
    assert texts == [tr.COMPANION_PREFIX + ENGLISH]
    assert metas == [{"url": "u", "category": "contact", "language": "en", "translated_from": "page_s1_000",
                      "dedupe_key": "page_s1_000", "synthesized": True}]
