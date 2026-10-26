import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from src.config import settings

DB_PATH = settings.chat_history_db_path

PREVIEW_MAX_LENGTH = 40


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_preview(question: str) -> str:
    question = question.strip()
    if len(question) <= PREVIEW_MAX_LENGTH:
        return question
    return question[:PREVIEW_MAX_LENGTH].rstrip() + "…"


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                device_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                preview TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                lang TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                source_label TEXT,
                source_url TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        # Pre-existing local databases from earlier experiments may not have
        # this column yet - add it instead of dropping their data.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}
        if "preview" not in columns:
            conn.execute("ALTER TABLE sessions ADD COLUMN preview TEXT")
        # every page an answer cites, as a JSON list of {title, url, category}; databases
        # created before answers could cite more than one page get the column added
        message_columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
        if "source_links" not in message_columns:
            conn.execute("ALTER TABLE messages ADD COLUMN source_links TEXT")


def ensure_session(session_id: str, device_id: str, first_question: str) -> None:
    """Create the session's row the first time it actually gets a message.

    Uses INSERT OR IGNORE so later messages in the same session never touch
    the row (and never overwrite the preview) once it exists.
    """
    with get_db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, device_id, created_at, preview) "
            "VALUES (?, ?, ?, ?)",
            (session_id, device_id, _now(), _make_preview(first_question)),
        )


def insert_message(
    session_id: str,
    lang: str,
    role: str,
    content: str,
    source_label: str | None = None,
    source_url: str | None = None,
    source_links: list[dict] | None = None,
) -> None:
    with get_db() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, lang, role, content, source_label, source_url, "
            "source_links, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, lang, role, content, source_label, source_url,
             json.dumps(source_links) if source_links else None, _now()),
        )


def get_messages(session_id: str, lang: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content, source_label, source_url, source_links, created_at FROM messages "
            "WHERE session_id = ? AND lang = ? ORDER BY created_at, id",
            (session_id, lang),
        ).fetchall()
    messages = [dict(row) for row in rows]
    for message in messages:
        message["source_links"] = json.loads(message["source_links"]) if message["source_links"] else []
    return messages


def get_sessions_for_device(device_id: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT session_id, created_at, preview FROM sessions "
            "WHERE device_id = ? ORDER BY created_at DESC",
            (device_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_session_owner(session_id: str) -> str | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT device_id FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    return row["device_id"] if row else None


def delete_session(session_id: str) -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
