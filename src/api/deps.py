import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import Depends, Request, Response

from src.vectordb.chroma_client import get_collection

if TYPE_CHECKING:
    import chromadb


DEVICE_COOKIE_NAME = "device_id"
SESSION_COOKIE_NAME = "session_id"
DEVICE_COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # ~1 year


@dataclass
class DeviceSession:
    device_id: str
    session_id: str


def get_device_id(request: Request, response: Response) -> str:
    """Anonymous, long-lived identifier for this browser/device.

    Set once on first visit; every later request reuses the same value so
    a device's sessions stay scoped to it.
    """
    device_id = request.cookies.get(DEVICE_COOKIE_NAME)
    if not device_id:
        device_id = str(uuid.uuid4())
        response.set_cookie(
            DEVICE_COOKIE_NAME,
            device_id,
            max_age=DEVICE_COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
            path="/",
        )
    return device_id


def get_device_and_session(
    request: Request,
    response: Response,
    device_id: str = Depends(get_device_id),
) -> DeviceSession:
    """Device id plus the currently active (browser-session-scoped) session id."""
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    if not session_id:
        session_id = str(uuid.uuid4())
        response.set_cookie(
            SESSION_COOKIE_NAME,
            session_id,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
            path="/",
        )
    return DeviceSession(device_id=device_id, session_id=session_id)
