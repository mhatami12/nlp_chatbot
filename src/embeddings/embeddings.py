
from functools import lru_cache

import torch
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.config import settings
from src.llm.model_provider import _resolve_device


class LazySentenceTransformerEmbeddingFunction(SentenceTransformerEmbeddingFunction):

    def __init__(self, model_name: str, device: str, normalize_embeddings: bool, **kwargs):
        # same attributes as the parent (get_config() reads them), without loading the model
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.kwargs = kwargs
        self._model = None

    def __call__(self, input):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if self.model_name not in self.models:
                self.models[self.model_name] = SentenceTransformer(
                    model_name_or_path=self.model_name, device=self.device, **self.kwargs)
            self._model = self.models[self.model_name]
        return super().__call__(input)


@lru_cache
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:

    device = settings.chroma_embedding_device
    if device == "auto":
        device = _resolve_device(device)
    return LazySentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
        device=device,
        normalize_embeddings=True,
    )


def configure_llamaindex_embed_model(device: str) -> None:
    gpu_kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device.startswith("cuda") else {}
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-m3",
        device=device,
        normalize=True,
        cache_folder=str(settings.cache_dir / "huggingface" / "hub"),
        **gpu_kwargs,
    )


def warm_up_embed_model() -> None:
    Settings.embed_model.get_query_embedding("Say OK.")
