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
    db_dir: str = str(BASE_DIR / "chroma_db")
    collection_name: str = "chroma_db"
    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_ssl: bool = True
    chroma_api_key: str | None = None
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 4
    # Cosine distance (0=identical, 2=opposite) above which a retrieved chunk is
    # discarded as irrelevant. Chosen from live queries against the production
    # collection (2026-09-04): in-scope questions (fee, deadlines, English
    # proficiency, mandatory modules, application, admission docs) scored
    # 0.26-0.40 on their top hit; clearly out-of-scope questions (weather on
    # Mars, baking a cake, World Cup trivia) scored 0.57-0.60. 0.45 sits in the
    # gap between the two clusters, closer to the out-of-scope side so genuine
    # in-scope questions aren't rejected.
    max_retrieval_distance: float = 0.45
    # Lightweight CPU/MPS-friendly cross-encoder for reranking the fused
    # candidate pool down to the final context size - no server/API dependency,
    # runs locally alongside the bge-m3 embedder and Qwen generator.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Size of the candidate pool each hybrid-search leg fetches for the reranker
    # to choose from - wider than the final context size so reranking has real
    # material to work with, not just re-sorting an already-narrow top-k.
    rerank_candidate_pool_size: int = 25
    # Multi-part questions (2+ numbered sub-questions, see src/retrieval/multipart.py):
    # each sub-question gets its own retrieval pass with this many chunks, instead of
    # all sub-questions sharing one pass of default_k chunks. Longer questions are
    # capped at multipart_max_subquestions passes (the rest are answered from the
    # general, whole-question context only).
    multipart_k_per_subquestion: int = 3
    multipart_max_subquestions: int = 10
    # PDFs attached to a question (POST /api/ask/attachment): how many files, the largest
    # accepted file, and how much of each file's extracted text is added to the prompt. The
    # files and their text are used for that one request only - never stored in ChromaDB or
    # in the chat history.
    max_attachments: int = 3
    max_attachment_size_bytes: int = 10 * 1024 * 1024
    attachment_max_chars: int = 2000
    # Qwen2.5-3B (about 6 GB in bf16, the whole app about 9 GB) fits on one 11 GB RTX 2080 Ti.
    # Chosen 2026-10-20 after comparing it with Phi-3-mini and Phi-4-mini on one 2080 Ti: it
    # quoted the sources almost word for word, while both Phi models paraphrased and dropped
    # details. The env variable CHATBOT_HF_MODEL_REPO (or .env) still overrides this.
    hf_model_repo: str = "Qwen/Qwen2.5-3B-Instruct"
    # Device for the embedding model, the reranker and a local generator (llm_backend "local").
    # "cpu" by default: the app never takes a GPU unless asked to. With llm_backend "vllm" the
    # generator runs on the vLLM server, and the two search models are fast enough on CPU;
    # with "auto" they had silently taken GPU memory on the shared server (seen 2026-10-28).
    # Set CHATBOT_DEVICE in .env to use an accelerator: "auto" (least-busy CUDA GPU, then
    # MPS, then CPU), or explicitly "cuda", "cuda:1", "mps" - e.g. "mps" on a Mac that runs
    # the generator locally, which would be very slow on CPU.
    device: str = "cpu"
    # Optional device_map for the generator only (embeddings and reranker keep `device`).
    # "auto" lets transformers/accelerate split the model across all visible GPUs - needed
    # on the shared server when no single free GPU fits the 7B model (e.g. two free 11 GB
    # RTX 2080 Ti: CUDA_VISIBLE_DEVICES=1,2 CHATBOT_LLM_DEVICE_MAP=auto ./start.sh).
    llm_device_map: str | None = None
    # Device for the SECOND bge-m3 copy: the one ChromaDB's embedding function loads when the
    # collection is opened. It only embeds documents at ingestion time - questions are embedded
    # by LlamaIndex's own copy (configure_llamaindex_embed_model, on `device`) - yet it was
    # loaded on the GPU on every server start (~2.2 GB in fp32). Found 2026-10-16: with
    # Phi-3-mini on one 11 GB RTX 2080 Ti the first /api/ask ran out of memory while loading
    # exactly this copy. "cpu" keeps it off the GPU; ingestion is slower, retrieval unchanged.
    chroma_embedding_device: str = "cpu"
    max_new_tokens: int = 512
    # 1.05 matches Qwen2.5-Instruct's own published generation_config.json default.
    # Higher values (e.g. 1.15) combined with greedy decoding (do_sample=False below)
    # can push the model off its preferred token path once common tokens get
    # penalized, which for Qwen surfaces as drifting into Chinese output -
    # observed with Qwen2.5-7B, more pronounced there than on the 3B model.
    repetition_penalty: float = 1.05
    generation_timeout_s: float = 90.0
    # Where the answers are generated:
    #   "local": the model hf_model_repo is loaded in this process (transformers, on `device`)
    #   "vllm":  the model runs on a separate vLLM server and is called over its
    #            OpenAI-compatible API (POST <llm_api_base>/chat/completions); nothing is
    #            loaded here. Embeddings and the reranker stay local in both modes.
    # Set the vllm values in .env, never in this file (the API key must not reach git):
    #   CHATBOT_LLM_BACKEND=vllm
    #   CHATBOT_LLM_API_BASE=http://<host>:<port>/v1
    #   CHATBOT_LLM_API_KEY=<key>
    #   CHATBOT_LLM_API_MODEL=<model id, as GET <llm_api_base>/models lists it>
    llm_backend: str = "local"
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_api_model: str = ""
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
