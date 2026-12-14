from src.retrieval.follow_up import MAX_TURNS, build_rewrite_prompt, looks_like_follow_up, standalone_question

HISTORY = [
    {"role": "user", "text": "what is the deadline for reregistration"},
    {"role": "assistant", "text": "The deadline for re-registration is from 15 January until 15 March for the "
                                  "Summer Semester."},
]


def _chat_replying(reply):
    calls = []

    def chat(prompt):
        calls.append(prompt)
        return reply
    return chat, calls


def test_a_follow_up_is_rewritten_with_the_chat():
    # 2026-11-30: "and for the winter semester?" alone matched the university sports page
    chat, calls = _chat_replying("What is the deadline for reregistration for the winter semester?")
    assert standalone_question("and for the winter semester?", HISTORY, chat) == \
        "What is the deadline for reregistration for the winter semester?"
    assert "what is the deadline for reregistration" in calls[0].user


def test_no_rewrite_without_a_chat_or_for_a_standalone_question():
    chat, calls = _chat_replying("should not be used")
    assert standalone_question("and for the winter semester?", [], chat) == "and for the winter semester?"
    assert standalone_question("Is TOEFL accepted?", HISTORY, chat) == "Is TOEFL accepted?"
    assert standalone_question("How much is the semester fee?", HISTORY, chat) == "How much is the semester fee?"
    assert calls == []


def test_a_rewrite_that_changes_the_message_or_adds_outside_words_is_rejected():
    # drops "winter"
    chat, _ = _chat_replying("What is the deadline for reregistration?")
    assert standalone_question("and for the winter semester?", HISTORY, chat) == "and for the winter semester?"
    # adds "tuition", which is in neither the message nor the chat
    chat, _ = _chat_replying("What is the tuition deadline for the winter semester?")
    assert standalone_question("and for the winter semester?", HISTORY, chat) == "and for the winter semester?"
    # the model failing is not the user's problem
    def broken(prompt):
        raise RuntimeError("vLLM down")
    assert standalone_question("and for the winter semester?", HISTORY, broken) == "and for the winter semester?"


def test_follow_up_cues():
    for message in ["and for the winter semester?", "what about the summer semester?", "for international students?",
                    "how much does it cost?", "where is that office?"]:
        assert looks_like_follow_up(message), message
    for message in ["Is TOEFL accepted?", "What is the deadline for re-registration in the winter semester?",
                    "Who is the study advisor for the NLP master's?"]:
        assert not looks_like_follow_up(message), message


def test_only_the_last_five_exchanges_are_used():
    history = []
    for i in range(8):
        history += [{"role": "user", "text": f"question {i}"}, {"role": "assistant", "text": f"answer {i}"}]
    prompt = build_rewrite_prompt("and that?", history).user
    assert "question 2" not in prompt and f"question {8 - MAX_TURNS}" in prompt and "answer 7" in prompt


def test_a_follow_up_may_leave_out_the_words_that_only_ask():
    # 2026-12-14: "please give me his phone number" was rewritten to "What is the phone number of
    # ...?" and rejected for dropping "give", so it was searched on its own
    history = [{"role": "user", "text": "who is head of nlp"},
               {"role": "assistant", "text": "The head of the programme is Prof. Dr. Example."}]
    chat, _ = _chat_replying("What is the phone number of Prof. Dr. Example?")
    assert standalone_question("please give me his phone number", history, chat) == \
        "What is the phone number of Prof. Dr. Example?"
    for message in ["gimme his phone number", "can you share his phone number?"]:
        chat, _ = _chat_replying("What is the phone number of Prof. Dr. Example?")
        assert standalone_question(message, history, chat) == "What is the phone number of Prof. Dr. Example?"
    # the words that carry the question still have to stay
    chat, _ = _chat_replying("What is the email of Prof. Dr. Example?")
    assert standalone_question("please give me his phone number", history, chat) == \
        "please give me his phone number"

