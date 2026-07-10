from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_dir: Path = Path("./data")
    data_sources_file: Path = Path("./data_sources.yaml")
    web_fetch_timeout: float = 30.0
    crawl_max_depth: int = 2
    crawl_allowed_domains: list[str] = ["uni-trier.de"]
    crawl_excluded_urls: list[str] = []
    crawl_max_pages: int = 200
    db_dir: str = "./chroma_db"
    collection_name: str = "chroma_db"
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 2
    model_name: str = "google/flan-t5-large"
    device: str = "auto"
    max_new_tokens: int = 256
    log_dir: Path = Path("./logs")
    log_level: str = "INFO"
    log_backup_days: int = 14

    model_config = {"env_prefix": "CHATBOT_"}


settings = Settings()
