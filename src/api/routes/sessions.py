import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from src.api.deps import DeviceSession, get_device_and_session, get_device_id
from src.api.schemas import (
    DeleteSessionResponse,
    HistoryResponse,
    NewSessionResponse,
    SessionsResponse,
)
from src.services.db import (
    delete_session,
    get_messages,
    get_session_owner,
    get_sessions_for_device,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["sessions"])


@router.get("/history", response_model=HistoryResponse)
def get_history(lang: str, ids: DeviceSession = Depends(get_device_and_session)) -> HistoryResponse:
    messages = get_messages(ids.session_id, lang)
    return HistoryResponse(session_id=ids.session_id, messages=messages)


@router.get("/sessions", response_model=SessionsResponse)
def list_sessions(device_id: str = Depends(get_device_id)) -> SessionsResponse:
    return SessionsResponse(sessions=get_sessions_for_device(device_id))


@router.post("/sessions/new", response_model=NewSessionResponse)
def new_session(
    request: Request,
    response: Response,
    device_id: str = Depends(get_device_id),
) -> NewSessionResponse:
    session_id = str(uuid.uuid4())
    response.set_cookie(
        "session_id",
        session_id,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    return NewSessionResponse(session_id=session_id)


@router.get("/sessions/{session_id}/messages", response_model=HistoryResponse)
def get_session_messages(
    session_id: str,
    lang: str,
    device_id: str = Depends(get_device_id),
) -> HistoryResponse:
    owner = get_session_owner(session_id)
    if owner is None or owner != device_id:
        raise HTTPException(status_code=404, detail="Session not found")
    return HistoryResponse(session_id=session_id, messages=get_messages(session_id, lang))


@router.delete("/sessions/{session_id}", response_model=DeleteSessionResponse)
def remove_session(
    session_id: str,
    response: Response,
    ids: DeviceSession = Depends(get_device_and_session),
) -> DeleteSessionResponse:
    owner = get_session_owner(session_id)
    if owner is None or owner != ids.device_id:
        raise HTTPException(status_code=404, detail="Session not found")

    was_active = session_id == ids.session_id
    delete_session(session_id)
    if was_active:
        response.delete_cookie("session_id", path="/")
    return DeleteSessionResponse(was_active=was_active)
