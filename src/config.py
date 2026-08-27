from pathlib import Path

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    data_dir: Path = BASE_DIR / "data"
    data_sources_file: Path = BASE_DIR / "data_sources.yaml"
    web_fetch_timeout: float = 30.0
    crawl_max_depth: int = 2
    crawl_allowed_domains: list[str] = ["uni-trier.de"]
    crawl_excluded_urls: list[str] = []
    crawl_max_pages: int = 200
    db_dir: str = str(BASE_DIR / "chroma_db")
    collection_name: str = "chroma_db"
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 4
    hf_model_repo: str = "Qwen/Qwen2.5-3B-Instruct"
    device: str = "auto"
    max_new_tokens: int = 512
    repetition_penalty: float = 1.15
    generation_timeout_s: float = 90.0
    log_dir: Path = BASE_DIR / "logs"
    log_level: str = "INFO"
    log_backup_days: int = 14
    cache_dir: Path = BASE_DIR / ".cache"
    chat_history_db_path: Path = BASE_DIR / "chat_history.db"

    model_config = {"env_prefix": "CHATBOT_"}


settings = Settings()
