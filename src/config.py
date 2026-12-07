from pathlib import Path

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    data_dir: Path = BASE_DIR / "data"
    data_sources_file: Path = BASE_DIR / "data_sources.yaml"
    web_fetch_timeout: float = 30.0
    crawl_max_depth: int = 2
    crawl_allowed_domains: list[str] = ["uni-trier.de"]
    crawl_excluded_urls: list[str] = [
        "/fachbereiche-faecher/fachbereich-v/",
        "/verwaltung/abteilung-iii-personal/",
        "/verwaltung/abteilung-i-finanzen/",
    ]
    crawl_max_pages: int = 200
    collection_name: str = "chroma_db"
    chroma_host: str
    chroma_port: int
    chroma_ssl: bool
    chroma_api_key: str | None = None
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 4
    max_retrieval_distance: float = 0.45
    rerank_rescue_min_score: float = 1.0
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_pool_size: int = 25
    programme_page_url: str = "https://www.uni-trier.de/universitaet/fachbereiche-faecher/fachbereich-ii/faecher/computerlinguistik-und-digital-humanities/studium/studienangebot/natural-language-processing-master"
    reranker_max_length: int | None = None
    multipart_k_per_subquestion: int = 3
    multipart_max_subquestions: int = 10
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
    log_backup_days: int = 60
    # questions per minute (0 = no limit, e.g. for load tests): from one browser (IP + the web UI's
    # client id), and from one IP address in total (many people may share one, e.g. in a seminar)
    rate_limit_per_minute: int = 20
    rate_limit_per_ip_per_minute: int = 300
    cache_dir: Path = BASE_DIR / ".cache"

    model_config = {
        "env_prefix": "CHATBOT_",
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
