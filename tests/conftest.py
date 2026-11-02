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
}.items():
    os.environ.setdefault(_name, _value)

import pytest

from src.services import db


@pytest.fixture(autouse=True)
def isolated_chat_db(tmp_path, monkeypatch):
    """Point chat persistence at a throwaway file so tests never touch the
    real chat_history.db in the project root."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "chat_history.db")
    db.init_db()
