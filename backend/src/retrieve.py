"""
Retrieval: question -> top-k closest chunks (with metadata, location, and cosine distance).

Supports:
- Hybrid search (vector + BM25 keyword search) enabled by default via config.DEFAULT_HYBRID
- Optional short-query rewriting (rewrite=True)
- Optional document filtering via source_filter (single filename or list of filenames)
- Safe handling of empty collections or filtered subsets smaller than k
"""
import os
from typing import Dict, List, Optional, Union

from . import config
from .embeddings import embed
from .ingest import get_collection

HYBRID_POOL = 10


def _normalize_filter(
    source_filter: Optional[Union[str, List[str]]]
) -> Optional[Union[str, List[str]]]:
    if source_filter is None:
        return None
    if isinstance(source_filter, str):
        cleaned = source_filter.strip()
        if not cleaned or cleaned.lower() in {"all", "all documents"}:
            return None
        return cleaned
    cleaned_list = [s.strip() for s in source_filter if s and s.strip()]
    return cleaned_list or None


def _build_where(source_filter: Optional[Union[str, List[str]]]) -> Optional[Dict]:
    norm = _normalize_filter(source_filter)
    if norm is None:
        return None
    if isinstance(norm, str):
        return {"source": norm}
    if len(norm) == 1:
        return {"source": norm[0]}
    return {"source": {"$in": norm}}


def _search(
    query: str,
    k: int,
    collection: str,
    source_filter: Optional[Union[str, List[str]]] = None,
) -> List[Dict]:
    if k <= 0:
        return []
    col = get_collection(collection)
    where = _build_where(source_filter)

    if where is not None:
        available = len((col.get(where=where, include=[]) or {}).get("ids") or [])
    else:
        available = col.count()

    if available == 0:
        return []

    n_results = min(k, available)
    query_kwargs = {
        "query_embeddings": embed([query]),
        "n_results": n_results,
    }
    if where is not None:
        query_kwargs["where"] = where

    res = col.query(**query_kwargs)
    return [
        {
            "id": cid,
            "text": doc,
            "source": meta["source"],
            "page": meta.get("page", 1),
            "location": meta.get("location") or f"Page {meta.get('page', 1)}",
            "distance": dist,
        }
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def _dist(h: Dict) -> float:
    return float("inf") if h["distance"] is None else h["distance"]


def merge_hits(hit_lists: List[List[Dict]], k: int, rrf_k: int = 60) -> List[Dict]:
    """Reciprocal Rank Fusion. A chunk found by several searches gets a boost."""
    scores: Dict[str, float] = {}
    best: Dict[str, Dict] = {}
    for hits in hit_lists:
        for rank, h in enumerate(hits, start=1):
            cid = h["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in best or _dist(h) < _dist(best[cid]):
                best[cid] = h
    ordered = sorted(scores, key=lambda c: (-scores[c], _dist(best[c])))
    return [dict(best[c]) for c in ordered[:k]]


def interleave_hits(hit_lists: List[List[Dict]], k: int) -> List[Dict]:
    """Round-robin fusion: best unseen hit from list 1, then list 2, ... repeated until k hits."""
    known: Dict[str, float] = {}
    for hits in hit_lists:
        for h in hits:
            if h["distance"] is not None and (h["id"] not in known or h["distance"] < known[h["id"]]):
                known[h["id"]] = h["distance"]
    out: List[Dict] = []
    seen = set()
    pos = [0] * len(hit_lists)
    while len(out) < k:
        progressed = False
        for i, hits in enumerate(hit_lists):
            while pos[i] < len(hits) and hits[pos[i]]["id"] in seen:
                pos[i] += 1
            if pos[i] < len(hits):
                h = dict(hits[pos[i]])
                pos[i] += 1
                h["distance"] = known.get(h["id"])
                seen.add(h["id"])
                out.append(h)
                progressed = True
                if len(out) == k:
                    break
        if not progressed:
            break
    return out


def fill_distances(hits: List[Dict], query: str, collection: str) -> List[Dict]:
    """Compute cosine distance (1 - dot product of normalized embeddings) for keyword-only hits."""
    missing = [h for h in hits if h["distance"] is None]
    if not missing:
        return hits
    q = embed([query])[0]
    res = get_collection(collection).get(ids=[h["id"] for h in missing], include=["embeddings"])
    emb = {cid: e for cid, e in zip(res["ids"], res["embeddings"])}
    for h in missing:
        e = emb.get(h["id"])
        h["distance"] = float("inf") if e is None else 1.0 - sum(a * b for a, b in zip(q, e))
    return hits


def retrieve(
    query: str,
    k: int = config.TOP_K,
    collection: str = config.DEFAULT_COLLECTION,
    rewrite: bool = False,
    hybrid: Optional[bool] = None,
    source_filter: Optional[Union[str, List[str]]] = None,
) -> List[Dict]:
    if hybrid is None:
        hybrid = config.DEFAULT_HYBRID

    norm_filter = _normalize_filter(source_filter)
    depth = max(k, HYBRID_POOL) if hybrid else k

    vec_hits = _search(query, depth, collection, source_filter=norm_filter)
    if not vec_hits and not hybrid:
        return []

    lists: List[List[Dict]] = [vec_hits] if vec_hits else []

    if rewrite and vec_hits:
        from .rewrite import expand_query, is_short
        if is_short(query):
            expanded = expand_query(query)
            if expanded.strip().lower() != query.strip().lower():
                if os.getenv("DOCUMIND_DEBUG") == "1":
                    print(f"  [debug] expanded query: {expanded!r}")
                exp_hits = _search(expanded, depth, collection, source_filter=norm_filter)
                if exp_hits:
                    lists.append(exp_hits)

    if hybrid:
        from .keyword import keyword_search
        kw = keyword_search(query, depth, collection, source_filter=norm_filter)
        if os.getenv("DOCUMIND_DEBUG") == "1":
            print(f"  [debug] keyword hits: {[(h['source'], h['location']) for h in kw[:5]]}")
        if kw:
            lists.append(kw)

    if not lists:
        return []
    if len(lists) == 1:
        return fill_distances(lists[0][:k], query, collection)

    method = os.getenv("DOCUMIND_FUSION", "interleave") if hybrid else "rrf"
    fused = interleave_hits(lists, k) if method == "interleave" else merge_hits(lists, k)
    return fill_distances(fused, query, collection)

def retrieve_with_trace(
    query: str,
    k: int = config.TOP_K,
    collection: str = config.DEFAULT_COLLECTION,
    rewrite: bool = False,
    hybrid: Optional[bool] = None,
    source_filter: Optional[Union[str, List[str]]] = None,
):
    """
    Run retrieval and return both the final hits and intermediate
    search results for the RAG Lab visualizer.

    The existing retrieve() function remains unchanged.
    """
    if hybrid is None:
        hybrid = config.DEFAULT_HYBRID

    norm_filter = _normalize_filter(source_filter)
    depth = max(k, HYBRID_POOL) if hybrid else k

    # Step 1: Vector search
    vec_hits = _search(
        query, depth, collection, source_filter=norm_filter
    )

    # Preserve copies for visualization
    vector_hits = [dict(h) for h in vec_hits]

    if not vec_hits and not hybrid:
        return [], {
            "query": query,
            "vector_hits": [],
            "keyword_hits": [],
            "expanded_query": None,
            "expanded_vector_hits": [],
            "fusion_method": "none",
        }

    lists = [vec_hits] if vec_hits else []

    # Step 2: Optional query rewriting
    expanded = None
    exp_hits = []

    if rewrite and vec_hits:
        from .rewrite import expand_query, is_short

        if is_short(query):
            expanded = expand_query(query)

            if expanded.strip().lower() != query.strip().lower():
                if os.getenv("DOCUMIND_DEBUG") == "1":
                    print(f"  [debug] expanded query: {expanded!r}")

                exp_hits = _search(
                    expanded,
                    depth,
                    collection,
                    source_filter=norm_filter,
                )

                if exp_hits:
                    lists.append(exp_hits)

    # Step 3: BM25 keyword search
    kw = []

    if hybrid:
        from .keyword import keyword_search

        kw = keyword_search(
            query, depth, collection, source_filter=norm_filter
        )

        if os.getenv("DOCUMIND_DEBUG") == "1":
            print(
                f"  [debug] keyword hits: "
                f"{[(h['source'], h['location']) for h in kw[:5]]}"
            )

        if kw:
            lists.append(kw)

    keyword_hits = [dict(h) for h in kw]
    expanded_hits = [dict(h) for h in exp_hits]

    # Step 4: Combine search results
    fusion_method = "none"

    if not lists:
        final_hits = []
    elif len(lists) == 1:
        final_hits = fill_distances(
            [dict(h) for h in lists[0][:k]], query, collection
        )
    else:
        fusion_method = (
            os.getenv("DOCUMIND_FUSION", "interleave")
            if hybrid else "rrf"
        )

        if fusion_method == "interleave":
            fused = interleave_hits(lists, k)
        else:
            fused = merge_hits(lists, k)

        final_hits = fill_distances(fused, query, collection)

    # Return normal results plus diagnostic information
    trace_data = {
        "query": query,
        "vector_hits": vector_hits,
        "keyword_hits": keyword_hits,
        "expanded_query": expanded,
        "expanded_vector_hits": expanded_hits,
        "fusion_method": fusion_method,
        "hybrid": hybrid,
        "rewrite": rewrite,
    }

    return final_hits, trace_data
