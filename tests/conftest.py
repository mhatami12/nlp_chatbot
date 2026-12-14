import os

# The servers have no defaults (src/config.py); tests never contact them, but the settings must
# exist before src.config is imported. Values from a real .env or environment are kept.
for _name, _value in {
    "CHATBOT_CHROMA_HOST": "chroma.test",
    "CHATBOT_CHROMA_PORT": "8000",
    "CHATBOT_CHROMA_SSL": "false",
    "CHATBOT_LLM_API_BASE": "http://vllm.test:8010/v1",
    "CHATBOT_LLM_API_KEY": "sk-test",
    "CHATBOT_LLM_API_MODEL": "test-model",
    # no translation calls to a model in tests (src/ingestion/translation.py has its own tests)
    "CHATBOT_TRANSLATE_GERMAN_CHUNKS": "false",
    # no link checks over the network in tests (src/services/link_check.py has its own tests)
    "CHATBOT_CHECK_SOURCE_LINKS": "false",
}.items():
    os.environ.setdefault(_name, _value)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_rate_limit():
    # the per-IP question limit (src/api/rate_limit.py) counts across tests otherwise
    from src.api.rate_limit import limiter
    limiter.reset()

