"""
End-to-end RAG pipeline:
question -> hybrid/vector retrieval -> floor & drop-off thresholding -> Groq LLM -> answer + citations.
"""
import os
import re
import sys
from typing import Dict, List, Optional, Union

from . import config
from .llm import generate_answer
from .retrieve import retrieve

NOT_FOUND = "I don't know based on the provided documents."


def _is_refusal(text: str) -> bool:
    normalized = text.strip().lower().replace("’", "'")
    return normalized.startswith("i don't know")


def filter_relevant_hits(
    hits: List[Dict],
    max_distance: float = config.MAX_DISTANCE,
    max_delta: float = config.MAX_DISTANCE_DELTA,
) -> List[Dict]:
    """Keep hits within the safe distance floor and relative score drop-off from the best hit."""
    valid = [h for h in hits if h.get("distance") is not None and h["distance"] != float("inf")]
    if not valid:
        return []

    best_dist = min(h["distance"] for h in valid)
    if best_dist > max_distance:
        return []

    cutoff = min(max_distance, best_dist + max_delta)
    return [h for h in valid if h["distance"] <= cutoff]


def answer(
    question: str,
    collection: str = config.DEFAULT_COLLECTION,
    rewrite: Optional[bool] = None,
    hybrid: Optional[bool] = None,
    source_filter: Optional[Union[str, List[str]]] = None,
    top_k: int = config.TOP_K,
) -> Dict:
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
            print(f"  [debug] {h['source']} ({loc}) distance={h['distance']:.3f}")

    relevant = filter_relevant_hits(hits)
    if not relevant:
        return {"answer": NOT_FOUND, "answerable": False, "citations": []}

    text = generate_answer(question, relevant)

    if _is_refusal(text):
        return {"answer": text, "answerable": False, "citations": []}

    # Extract passage numbers actually cited by the LLM: [2] or 【2】
    used = sorted(
        {
            int(n)
            for n in re.findall(r"[\[\u3010](\d+)[\]\u3011]", text)
            if 1 <= int(n) <= len(relevant)
        }
    )
    cited_pairs = [(i, relevant[i - 1]) for i in used] if used else list(enumerate(relevant, start=1))

    citations = []
    seen_ids = set()
    for idx, h in cited_pairs:
        if h["id"] in seen_ids:
            continue
        seen_ids.add(h["id"])
        citations.append(
            {
                "index": idx,
                "source": h["source"],
                "page": h.get("page", 1),
                "location": h.get("location") or f"Page {h.get('page', 1)}",
                "snippet": h["text"],
                "distance": round(float(h["distance"]), 4),
            }
        )

    return {"answer": text, "answerable": True, "citations": citations}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    out = answer(q)
    print("\n" + out["answer"])
    print(f"\nAnswerable: {out['answerable']}")
    for c in out["citations"]:
        print(f"  - [{c['index']}] {c['source']} ({c['location']}) [dist={c['distance']}]")
