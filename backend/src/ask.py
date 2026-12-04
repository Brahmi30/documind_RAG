
"""
End-to-end RAG pipeline:
question -> retrieval -> filtering -> Groq -> answer + citations.

Also supports answer_with_trace() for the DocuMind RAG Lab.
"""

import os
import re
import sys
from typing import Dict, List, Optional, Union

from . import config
from .embeddings import embed
from .ingest import get_collection
from .llm import generate_answer, generate_answer_with_prompt
from .retrieve import retrieve, retrieve_with_trace
from .trace import build_trace

NOT_FOUND = "I don't know based on the provided documents."


def _is_refusal(text: str) -> bool:
    normalized = text.strip().lower().replace("’", "'")
    return normalized.startswith("i don't know")


def filter_relevant_hits(
    hits: List[Dict],
    max_distance: float = config.MAX_DISTANCE,
    max_delta: float = config.MAX_DISTANCE_DELTA,
) -> List[Dict]:
    """Keep hits within the safe distance floor and relative score drop-off."""
    valid = [
        h for h in hits
        if h.get("distance") is not None
        and h["distance"] != float("inf")
    ]

    if not valid:
        return []

    best_dist = min(h["distance"] for h in valid)

    if best_dist > max_distance:
        return []

    cutoff = min(max_distance, best_dist + max_delta)

    return [h for h in valid if h["distance"] <= cutoff]


def _extract_citations(text: str, relevant: List[Dict]) -> List[Dict]:
    """Extract citations actually used by the LLM."""

    used = sorted({
        int(n)
        for n in re.findall(r"[\[\u3010](\d+)[\]\u3011]", text)
        if 1 <= int(n) <= len(relevant)
    })

    cited_pairs = (
        [(i, relevant[i - 1]) for i in used]
        if used
        else list(enumerate(relevant, start=1))
    )

    citations = []
    seen_ids = set()

    for idx, hit in cited_pairs:
        if hit["id"] in seen_ids:
            continue

        seen_ids.add(hit["id"])

        citations.append({
            "index": idx,
            "source": hit["source"],
            "page": hit.get("page", 1),
            "location": hit.get("location") or f"Page {hit.get('page', 1)}",
            "snippet": hit["text"],
            "distance": round(float(hit["distance"]), 4),
        })

    return citations


def answer(
    question: str,
    collection: str = config.DEFAULT_COLLECTION,
    rewrite: Optional[bool] = None,
    hybrid: Optional[bool] = None,
    source_filter: Optional[Union[str, List[str]]] = None,
    top_k: int = config.TOP_K,
) -> Dict:
    """Existing normal answer function. Its return format is unchanged."""

    if rewrite is None:
        rewrite = os.getenv("DOCUMIND_REWRITE", "0") == "1"

    if hybrid is None:
        hybrid = os.getenv("DOCUMIND_HYBRID", "1") == "1"

    hits = retrieve(
        question,
        k=top_k,
        collection=collection,
        rewrite=rewrite,
        hybrid=hybrid,
        source_filter=source_filter,
    )

    if os.getenv("DOCUMIND_DEBUG") == "1":
        for h in hits:
            loc = h.get("location") or f"Page {h.get('page', 1)}"
            print(
                f"  [debug] {h['source']} ({loc}) "
                f"distance={h['distance']:.3f}"
            )

    relevant = filter_relevant_hits(hits)

    if not relevant:
        return {
            "answer": NOT_FOUND,
            "answerable": False,
            "citations": [],
        }

    text = generate_answer(question, relevant)

    if _is_refusal(text):
        return {
            "answer": text,
            "answerable": False,
            "citations": [],
        }

    citations = _extract_citations(text, relevant)

    return {
        "answer": text,
        "answerable": True,
        "citations": citations,
    }


def answer_with_trace(
    question: str,
    collection: str = config.DEFAULT_COLLECTION,
    rewrite: Optional[bool] = None,
    hybrid: Optional[bool] = None,
    source_filter: Optional[Union[str, List[str]]] = None,
    top_k: int = config.TOP_K,
):
    """
    Run the RAG pipeline and return:
    1. The normal answer result.
    2. A trace containing actual intermediate execution data.
    """

    if rewrite is None:
        rewrite = os.getenv("DOCUMIND_REWRITE", "0") == "1"

    if hybrid is None:
        hybrid = os.getenv("DOCUMIND_HYBRID", "1") == "1"

    # Step 1: Run retrieval and capture its intermediate results.
    hits, retrieval_trace = retrieve_with_trace(
        question,
        k=top_k,
        collection=collection,
        rewrite=rewrite,
        hybrid=hybrid,
        source_filter=source_filter,
    )

    # Step 2: Apply the same relevance filtering as normal DocuMind.
    relevant = filter_relevant_hits(hits)

    # Step 3: Collect unique chunks from all retrieval stages.
    all_hits = (
        retrieval_trace["vector_hits"]
        + retrieval_trace["expanded_vector_hits"]
        + retrieval_trace["keyword_hits"]
        + hits
    )

    unique_hits = []
    seen_ids = set()

    for hit in all_hits:
        if hit["id"] not in seen_ids:
            seen_ids.add(hit["id"])
            unique_hits.append(dict(hit))

    # Step 4: Get actual stored chunk embeddings from ChromaDB.
    chunk_vectors = []
    traced_chunks = []

    if unique_hits:
        stored = get_collection(collection).get(
            ids=[h["id"] for h in unique_hits],
            include=["embeddings"],
        )

        embedding_map = {
            cid: vector
            for cid, vector in zip(
                stored["ids"],
                stored["embeddings"],
            )
        }

        for hit in unique_hits:
            vector = embedding_map.get(hit["id"])

            if vector is not None:
                traced_chunks.append(hit)
                chunk_vectors.append(vector.tolist())

    # Step 5: Calculate the actual question embedding.
    query_vector = embed([question])[0]

    # Step 6: Generate the answer using the actual relevant context.
    prompt = ""
    citations = []

    if not relevant:
        result = {
            "answer": NOT_FOUND,
            "answerable": False,
            "citations": [],
        }
        answer_text = NOT_FOUND

    else:
        answer_text, prompt = generate_answer_with_prompt(
            question,
            relevant,
        )

        if _is_refusal(answer_text):
            result = {
                "answer": answer_text,
                "answerable": False,
                "citations": [],
            }
        else:
            citations = _extract_citations(answer_text, relevant)

            result = {
                "answer": answer_text,
                "answerable": True,
                "citations": citations,
            }

    # Step 7: Build the visualization trace.
    trace = build_trace(
        question=question,
        chunks=traced_chunks,
        chunk_vecs=chunk_vectors,
        query_vec=query_vector,
        vector_hits=retrieval_trace["vector_hits"],
        keyword_hits=retrieval_trace["keyword_hits"],
        kept_ids=[h["id"] for h in relevant],
        prompt=prompt,
        answer=answer_text,
        citations=result["citations"],
        params={
            "chunk_size": config.CHUNK_SIZE,
            "overlap": config.CHUNK_OVERLAP,
            "top_k": top_k,
            "hybrid": hybrid,
            "rewrite": rewrite,
            "fusion_method": retrieval_trace["fusion_method"],
            "expanded_query": retrieval_trace["expanded_query"],
        },
    )

    return {
        "result": result,
        "trace": trace,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    out = answer(q)

    print("\n" + out["answer"])
    print(f"\nAnswerable: {out['answerable']}")

    for citation in out["citations"]:
        print(
            f"  - [{citation['index']}] {citation['source']} "
            f"({citation['location']}) "
            f"[dist={citation['distance']}]"
        )
