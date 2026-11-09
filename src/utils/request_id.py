"""A short id for every HTTP request, so all log lines of one request can be found with one
grep:   docker compose logs chatbot | grep <id>

RequestIdMiddleware takes the id from an incoming X-Request-ID header (e.g. set by a reverse
proxy) or creates a new one, keeps it in a context variable for the whole request (also in the
threadpool where FastAPI runs the sync endpoints), and returns it in the X-Request-ID response
header. RequestIdFilter puts it into every log record as %(request_id)s ("-" outside a request).
"""
import contextvars
import logging
import re
import uuid

from starlette.middleware.base import BaseHTTPMiddleware

REQUEST_ID_HEADER = "X-Request-ID"
_NO_REQUEST = "-"
# an incoming id is only reused if it is short and harmless in a log line
_VALID_INCOMING_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default=_NO_REQUEST)


def get_request_id() -> str:
    """The id of the request being handled, "-" outside a request (e.g. at startup)."""
    return _request_id.get()


def new_request_id() -> str:
    return uuid.uuid4().hex[:8]


class RequestIdFilter(logging.Filter):
    """Adds record.request_id, for the %(request_id)s field of the log format."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = incoming if _VALID_INCOMING_ID.match(incoming) else new_request_id()
        token = _request_id.set(request_id)
        try:
            response = await call_next(request)
        finally:
            _request_id.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
