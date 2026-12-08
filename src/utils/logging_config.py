import logging
import re
from datetime import date, timedelta
from pathlib import Path

from src.config import settings
from src.utils.request_id import RequestIdFilter

_DAILY_FILE = re.compile(r"^app_(\d{4}-\d{2}-\d{2})\.log$")


class DailyFileHandler(logging.FileHandler):

    def __init__(self, directory: Path, backup_days: int):
        self.directory = directory
        self.backup_days = backup_days
        self.day = date.today()
        super().__init__(self._path(self.day), encoding="utf-8", delay=True)
        self._delete_old_files()

    def _path(self, day: date) -> Path:
        return self.directory / f"app_{day.isoformat()}.log"

    def emit(self, record: logging.LogRecord) -> None:
        # called with the handler lock held (Handler.handle), so the switch is thread-safe
        today = date.today()
        if today != self.day:
            self.close()
            self.day = today
            self.baseFilename = str(self._path(today).resolve())
            self._delete_old_files()
        super().emit(record)

    def _delete_old_files(self) -> None:
        oldest_kept = self.day - timedelta(days=self.backup_days - 1)
        for path in self.directory.glob("app_*.log"):
            match = _DAILY_FILE.match(path.name)
            if match and date.fromisoformat(match.group(1)) < oldest_kept:
                path.unlink(missing_ok=True)


class _SkipHuggingFaceRequests(logging.Filter):

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "httpx" and "huggingface.co" in record.getMessage())


LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s"


class RequestIdOnEveryLineFormatter(logging.Formatter):
    """Writes the request id at the start of every line of a multi-line record (the steps of
    src/utils/pipeline_log.py, tracebacks), so that `grep <request id>` shows one request
    completely, also when the lines of many requests are mixed under load."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if "\n" not in text:
            return text
        first, *rest = text.split("\n")
        prefix = f"[{getattr(record, 'request_id', '-')}] "
        return "\n".join([first, *(prefix + line for line in rest)])


def setup_logging() -> None:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = DailyFileHandler(settings.log_dir, settings.log_backup_days)
    stream_handler = logging.StreamHandler()
    formatter = RequestIdOnEveryLineFormatter(LOG_FORMAT)
    # on the handlers, not a logger: every record that is written gets the request id,
    # whichever logger it comes from (src.*, httpx, ...)
    for handler in (file_handler, stream_handler):
        handler.addFilter(RequestIdFilter())
        handler.addFilter(_SkipHuggingFaceRequests())
        handler.setFormatter(formatter)
    logging.basicConfig(level=settings.log_level, handlers=[file_handler, stream_handler])
    # one line per HTTP call to ChromaDB and vLLM is noise between the steps of a question;
    # failed calls still show up as errors of the code that made them
    logging.getLogger("httpx").setLevel(logging.WARNING)
