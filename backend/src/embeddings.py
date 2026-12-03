"""Embeddings via Hugging Face Inference API (zero local RAM overhead)."""
import math
import os
from typing import List

import requests

from .config import EMBED_MODEL

HF_API_URL = "https://router." + "huggingface.co/hf-inference/models/" + EMBED_MODEL + "/pipeline/feature-extraction"


def _normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def embed(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN environment variable is missing on the backend. "
            "Add a free Hugging Face access token in Render Environment Variables."
        )

    headers = {"Authorization": f"Bearer {hf_token}"}
    resp = requests.post(
        HF_API_URL,
        headers=headers,
        json={"inputs": texts, "options": {"wait_for_model": True}},
        timeout=30,
    )
    resp.raise_for_status()
    vectors = resp.json()

    # Handle nested token-level embeddings if returned instead of sentence pooling
    if vectors and isinstance(vectors[0][0], list):
        pooled = []
        for token_vecs in vectors:
            dim = len(token_vecs[0])
            avg = [sum(t[d] for t in token_vecs) / len(token_vecs) for d in range(dim)]
            pooled.append(_normalize(avg))
        return pooled

    return [_normalize(v) for v in vectors]
