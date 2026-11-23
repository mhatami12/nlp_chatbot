from pathlib import Path
from unittest.mock import Mock

from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from src import vectordb
from src.vectordb.chroma_client import _build_client, get_collection
from src.config import settings


def test_chroma_onnx_cache_uses_project_directory():
    expected = settings.cache_dir / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    assert ONNXMiniLM_L6_V2.DOWNLOAD_PATH == expected
    assert isinstance(ONNXMiniLM_L6_V2.DOWNLOAD_PATH, Path)


def test_get_collection_uses_project_embedding_cache(monkeypatch):
    client = Mock()
    collection = Mock()
    collection.name = settings.collection_name
    client.get_or_create_collection.return_value = collection
    monkeypatch.setattr(vectordb.chroma_client, "_build_client", lambda: client)
    get_collection.cache_clear()
    try:
        result = get_collection()
    finally:
        get_collection.cache_clear()

    assert result is collection
    assert collection.name == settings.collection_name


def test_build_client_sends_bearer_auth_when_api_key_is_set(monkeypatch):
    client_factory = Mock()
    monkeypatch.setattr(settings, "chroma_api_key", "test-token")
    monkeypatch.setattr(vectordb.chroma_client.chromadb, "HttpClient", client_factory)

    _build_client()

    assert client_factory.call_args.kwargs["headers"] == {"Authorization": "Bearer test-token"}
