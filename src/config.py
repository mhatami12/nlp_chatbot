from pathlib import Path

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    data_dir: Path = BASE_DIR / "data"
    data_sources_file: Path = BASE_DIR / "data_sources.yaml"
    web_fetch_timeout: float = 30.0
    crawl_max_depth: int = 2
    crawl_allowed_domains: list[str] = ["uni-trier.de"]
    # Branches reachable from our seed pages within crawl_max_depth hops that belong to
    # unrelated faculties/departments (confirmed via investigation: Fachbereich V is
    # Regional- und Umweltwissenschaften, not the NLP program's Fachbereich II; the
    # abteilung-i/-iii pages are finance/HR admin content). Crawled anyway because the
    # crawler follows every internal link, not just NLP-program-relevant ones.
    crawl_excluded_urls: list[str] = [
        "/fachbereiche-faecher/fachbereich-v/",
        "/verwaltung/abteilung-iii-personal/",
        "/verwaltung/abteilung-i-finanzen/",
    ]
    crawl_max_pages: int = 200
    collection_name: str = "chroma_db"
    # The shared ChromaDB server and the vLLM server: required, no defaults (set in .env,
    # never in git). The app has no local fallback for either and refuses to start without them.
    chroma_host: str
    chroma_port: int
    chroma_ssl: bool
    chroma_api_key: str | None = None
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 4
    max_retrieval_distance: float = 0.45
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_pool_size: int = 25
    multipart_k_per_subquestion: int = 3
    multipart_max_subquestions: int = 10
    max_attachments: int = 3
    max_attachment_size_bytes: int = 10 * 1024 * 1024
    attachment_max_chars: int = 2000
    device: str = "cpu"
    chroma_embedding_device: str = "cpu"
    max_new_tokens: int = 512
    repetition_penalty: float = 1.05
    generation_timeout_s: float = 90.0
    llm_api_base: str
    llm_api_key: str
    llm_api_model: str
    log_dir: Path = BASE_DIR / "logs"
    log_level: str = "INFO"
    log_backup_days: int = 14
    cache_dir: Path = BASE_DIR / ".cache"
    chat_history_db_path: Path = BASE_DIR / "chat_history.db"

    model_config = {
        "env_prefix": "CHATBOT_",
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
