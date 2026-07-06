from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_dir: Path = Path("./data")
    db_dir: str = "./chroma_db"
    collection_name: str = "chroma_db"
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_k: int = 2
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout: float = 60.0

    model_config = {"env_prefix": "CHATBOT_"}


settings = Settings()
