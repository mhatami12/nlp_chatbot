import getpass
import json
import logging
import socket
import time
from datetime import datetime, timezone

from src.config import settings

logger = logging.getLogger(__name__)

DELETIONS_FILE = "chroma_deletions.jsonl"
_LOOKUP_BATCH = 500


def with_timestamps(collection, ids: list[str], metadatas: list[dict], now: int | None = None) -> list[dict]:
    now = int(time.time()) if now is None else now
    created: dict[str, int] = {}
    if hasattr(collection, "get"):
        for start in range(0, len(ids), _LOOKUP_BATCH):
            try:
                stored = collection.get(ids=ids[start:start + _LOOKUP_BATCH], include=["metadatas"])
            except Exception as exc:  # noqa: BLE001 - a failed lookup only loses created_at
                logger.warning("Could not read the stored created_at values: %s", exc)
                break
            for chunk_id, meta in zip(stored.get("ids") or [], stored.get("metadatas") or []):
                if meta and isinstance(meta.get("created_at"), int):
                    created[chunk_id] = meta["created_at"]
    return [{**(meta or {}), "created_at": created.get(chunk_id, now), "updated_at": now}
            for chunk_id, meta in zip(ids, metadatas)]


def _user() -> str:
    # getpass.getuser() fails in a container whose user id has no name; the record is still written
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return "?"


def record_deletion(collection_name: str, ids: list[str], reason: str, now: int | None = None) -> None:
    now = int(time.time()) if now is None else now
    entry = {
        "deleted_at": now,
        "deleted_at_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
        "machine": socket.gethostname(),
        "user": _user(),
        "collection": collection_name,
        "reason": reason,
        "count": len(ids),
        "ids": ids,
    }
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.log_dir / DELETIONS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.warning("Deleting %d chunk(s) from %r (%s); recorded in %s", len(ids), collection_name, reason,
                   DELETIONS_FILE)


def delete_chunks(collection, ids: list[str], reason: str) -> None:
    if not ids:
        return
    record_deletion(getattr(collection, "name", "?"), list(ids), reason)
    collection.delete(ids=ids)
