import pytest

from src.services import db


@pytest.fixture(autouse=True)
def isolated_chat_db(tmp_path, monkeypatch):
    """Point chat persistence at a throwaway file so tests never touch the
    real chat_history.db in the project root."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "chat_history.db")
    db.init_db()
