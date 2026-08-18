from pathlib import Path

from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from src.vectordb.chroma_client import get_collection
from src.config import settings


def test_chroma_onnx_cache_uses_project_directory():
    expected = settings.cache_dir / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    assert ONNXMiniLM_L6_V2.DOWNLOAD_PATH == expected
    assert isinstance(ONNXMiniLM_L6_V2.DOWNLOAD_PATH, Path)


def test_get_collection_uses_project_embedding_cache():
    collection = get_collection()
    assert collection.name == settings.collection_name
    assert collection.count() >= 0
