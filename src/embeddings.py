"""Embeddings with a Hugging Face sentence-transformer (loaded lazily once, reused)."""
from functools import lru_cache
from typing import List

from .config import EMBED_MODEL


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: List[str]) -> List[List[float]]:
    # normalized vectors -> cosine similarity behaves nicely
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
