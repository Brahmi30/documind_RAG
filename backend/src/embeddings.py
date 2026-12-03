"""Local ONNX embeddings via FastEmbed (runs sentence-transformers/all-MiniLM-L6-v2 in ~110MB RAM)."""
from functools import lru_cache
from typing import List

from fastembed import TextEmbedding

from .config import EMBED_MODEL


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


def embed(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    model = _get_model()
    return [vec.tolist() for vec in model.embed(texts)]
