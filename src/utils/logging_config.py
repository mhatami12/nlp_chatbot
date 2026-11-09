import logging
from logging.handlers import TimedRotatingFileHandler

from src.config import settings
from src.utils.request_id import RequestIdFilter


def setup_logging() -> None:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = TimedRotatingFileHandler(
        settings.log_dir / "app.log",
        when="midnight",
        backupCount=settings.log_backup_days,
        encoding="utf-8",
    )
    stream_handler = logging.StreamHandler()
    # on the handlers, not a logger: every record that is written gets the request id,
    # whichever logger it comes from (src.*, httpx, ...)
    for handler in (file_handler, stream_handler):
        handler.addFilter(RequestIdFilter())
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s",
        handlers=[file_handler, stream_handler],
    )
