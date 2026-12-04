
"""Utilities for capturing and preparing real RAG execution traces."""

from typing import Dict, List, Optional

import numpy as np


def preview_vec(vec, n: int = 12) -> List[float]:
    """Return the first n embedding values for display."""
    if vec is None:
        return []

    return [round(float(value), 4) for value in list(vec)[:n]]


def project_2d(chunk_vecs, query_vec=None):
    """
    Project chunk embeddings and an optional query embedding into 2D.
    Used only for visualization, never for actual retrieval.
    """
    vectors = [np.asarray(v, dtype=float) for v in chunk_vecs]

    has_query = query_vec is not None
    if has_query:
        vectors.append(np.asarray(query_vec, dtype=float))

    if not vectors:
        return [], None

    matrix = np.vstack(vectors)

    if matrix.shape[0] == 1:
        return [[0.0, 0.0]], None

    centered = matrix - matrix.mean(axis=0)

    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:2].T
        projected = centered @ components
    except np.linalg.LinAlgError:
        projected = np.zeros((matrix.shape[0], 2))

    if projected.shape[1] == 1:
        projected = np.column_stack(
            [projected[:, 0], np.zeros(projected.shape[0])]
        )

    coordinates = [
        [round(float(point[0]), 4), round(float(point[1]), 4)]
        for point in projected
    ]

    if has_query:
        return coordinates[:-1], coordinates[-1]

    return coordinates, None


def _normalize_hits(hits, include_terms=False):
    """Keep retrieval hit details instead of reducing hits to ID strings."""
    normalized = []

    for hit in hits or []:
        if isinstance(hit, dict):
            hit_id = hit.get("id")
            if hit_id is None:
                continue

            item = {
                "id": str(hit_id),
                "distance": hit.get("distance"),
            }

            if include_terms:
                terms = (
                    hit.get("terms")
                    or hit.get("matched_terms")
                    or hit.get("keywords")
                    or []
                )
                item["terms"] = list(terms)

            normalized.append(item)

        else:
            normalized.append({
                "id": str(hit),
                "distance": None,
                **({"terms": []} if include_terms else {}),
            })

    return normalized


def _citation_chunk_id(citation, chunks):
    """Match a citation to its actual retrieved chunk."""
    if citation.get("id") is not None:
        return str(citation["id"])

    source = citation.get("source")
    page = citation.get("page")
    snippet = citation.get("snippet") or ""

    for chunk in chunks:
        if source and chunk.get("source") != source:
            continue

        if page is not None and chunk.get("page") != page:
            continue

        chunk_text = chunk.get("text", "")

        if snippet and snippet[:80] not in chunk_text:
            continue

        return chunk["id"]

    return None


def build_trace(
    question: str,
    chunks: List[Dict],
    chunk_vecs,
    query_vec,
    vector_hits=None,
    keyword_hits=None,
    kept_ids=None,
    prompt: str = "",
    answer: str = "",
    citations=None,
    params: Optional[Dict] = None,
    doc_name: str = "",
    pages: int = 0,
    max_chunks: int = 60,
) -> Dict:
    """
    Build the real execution trace consumed by the RAG Lab visualizer.

    `chunks` and `chunk_vecs` must have matching order.
    Only actual execution data should be passed here.
    """
    chunks = (chunks or [])[:max_chunks]
    chunk_vecs = (chunk_vecs or [])[:max_chunks]

    coordinates, query_xy = project_2d(chunk_vecs, query_vec)

    traced_chunks = []

    for index, chunk in enumerate(chunks):
        vector = chunk_vecs[index] if index < len(chunk_vecs) else []

        traced_chunks.append({
            "id": str(chunk.get("id", index)),
            "text": chunk.get("text", ""),
            "source": chunk.get("source", ""),
            "page": chunk.get("page"),
            "location": chunk.get("location", ""),
            "distance": chunk.get("distance"),
            "vec": preview_vec(vector),
            "vector": preview_vec(vector),
            "xy": coordinates[index] if index < len(coordinates) else [0.0, 0.0],
        })

    traced_vector_hits = _normalize_hits(vector_hits)
    traced_keyword_hits = _normalize_hits(keyword_hits, include_terms=True)

    traced_citations = []

    for citation in citations or []:
        citation_data = dict(citation)
        citation_index = citation_data.get(
            "index", citation_data.get("n")
        )

        chunk_id = _citation_chunk_id(citation_data, traced_chunks)

        traced_citations.append({
            "n": citation_index,
            "id": chunk_id,
            "source": citation_data.get("source", ""),
            "page": citation_data.get("page"),
            "snippet": citation_data.get("snippet", ""),
        })

    query_preview = preview_vec(query_vec)

    return {
        "question": question,
        "params": {
            **(params or {}),
            "dim": len(query_vec) if query_vec is not None else 0,
            "doc_name": doc_name,
            "pages": pages,
        },
        "chunks": traced_chunks,
        "query": {
            "vec": query_preview,
            "vector": query_preview,
            "xy": query_xy,
        },
        "vector_hits": traced_vector_hits,
        "keyword_hits": traced_keyword_hits,
        "kept": [str(item) for item in (kept_ids or [])],
        "prompt": prompt,
        "answer": answer,
        "citations": traced_citations,
        "is_demo": False,
    }
