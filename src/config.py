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
    # relevance of a reranked chunk (src/retrieval/postprocessors.py RelevancePostprocessor): kept
    # when the cross-encoder scores it at least min_rerank_score, or its vector distance is at most
    # confident_max_distance. Measured 2026-11-26 on the 300 test questions + 21 paraphrases vs 40
    # off-topic questions: in-scope 309/321 kept, off-topic 4/40 (the distance-only rule: 310 / 13)
    min_rerank_score: float = -5.0
    # at most this many augmented email Q&A chunks (scripts/augment_email_qa.py) among the k results:
    # they are answers to individual students and complement the official pages; uncapped they took
    # all k slots for eligibility questions and the programme page with the rule was lost (2026-11-26)
    max_augmented_hits: int = 1
    # augmented chunks allowed among the candidates that go to the reranker (per search leg)
    max_augmented_candidates: int = 8
    # German chunks get an English companion chunk at ingestion (src/ingestion/translation.py)
    translate_german_chunks: bool = True
    confident_max_distance: float = 0.40
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_pool_size: int = 25
    programme_page_url: str = "https://www.uni-trier.de/universitaet/fachbereiche-faecher/fachbereich-ii/faecher/computerlinguistik-und-digital-humanities/studium/studienangebot/natural-language-processing-master"
    reranker_max_length: int | None = None
    # src/services/contact_fallback.py: after this many answers in a row, or this many in one chat,
    # without a result or a link, the answer refers the user to the NLP Study Advisor
    advisor_email: str = "nlp@uni-trier.de"
    fallback_after_consecutive: int = 2
    fallback_after_total: int = 5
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
    # src/services/link_check.py: a chip whose link is only written in a source's text is checked
    # before it is shown and dropped when the page does not exist (404/410)
    check_source_links: bool = True
    link_check_timeout_s: float = 2.0
    link_check_cache_hours: float = 24.0
    cache_dir: Path = BASE_DIR / ".cache"

    model_config = {
        "env_prefix": "CHATBOT_",
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
