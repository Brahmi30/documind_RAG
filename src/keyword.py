"""
Keyword search (BM25) over the chunks already stored in ChromaDB.

Why: embeddings capture semantic meaning but can blur rare exact terms, IDs, or names.
BM25 rewards rare query words (high IDF) and pairs naturally with vector search.
Supports source_filter and automatic cache invalidation when collection contents change.
"""
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

from .ingest import get_collection

STOPWORDS = frozenset("""
a an and are as at be been by can could did do does for from had has have how i if in into is it
its of on or that the their them then there these they this those to was were what when where
which who whom why will with would you your about between
""".split())

K1, B = 1.5, 0.75


def tokenize(text: str) -> List[str]:
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if len(t) < 2 or t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
        out.append(t)
    return out


class BM25Index:
    def __init__(self, ids: List[str], docs: List[str], metas: List[Dict]):
        self.ids, self.docs, self.metas = ids, docs, metas
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.length = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.length) / len(self.length)) if self.length else 1.0
        self.avg = self.avg or 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(
        self,
        query: str,
        k: int,
        source_filter: Optional[Union[str, List[str]]] = None,
    ) -> List[Dict]:
        if not self.ids or k <= 0:
            return []

        allowed: Optional[set] = None
        if isinstance(source_filter, str) and source_filter and source_filter != "All Documents":
            allowed = {source_filter}
        elif isinstance(source_filter, list) and source_filter:
            allowed = set(source_filter)

        q = set(tokenize(query))
        if not q:
            return []

        scored = []
        for i, tf in enumerate(self.tf):
            if allowed is not None and self.metas[i].get("source") not in allowed:
                continue
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    denom = f + K1 * (1 - B + B * self.length[i] / self.avg)
                    s += self.idf[t] * f * (K1 + 1) / denom
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [
            {
                "id": self.ids[i],
                "text": self.docs[i],
                "source": self.metas[i]["source"],
                "page": self.metas[i].get("page", 1),
                "location": self.metas[i].get("location") or f"Page {self.metas[i].get('page', 1)}",
                "distance": None,  # filled in later by retrieve.fill_distances
            }
            for _, i in scored[:k]
        ]


# Cache stores (collection_count, BM25Index) so external ingestions also refresh safely
_CACHE: Dict[str, Tuple[int, BM25Index]] = {}


def invalidate_cache(collection: Optional[str] = None) -> None:
    if collection is None:
        _CACHE.clear()
    else:
        _CACHE.pop(collection, None)


def keyword_search(
    query: str,
    k: int,
    collection: str,
    source_filter: Optional[Union[str, List[str]]] = None,
) -> List[Dict]:
    col = get_collection(collection)
    count = col.count()
    if count == 0:
        _CACHE.pop(collection, None)
        return []

    cached = _CACHE.get(collection)
    if cached is None or cached[0] != count:
        res = col.get(include=["documents", "metadatas"])
        idx = BM25Index(res["ids"], res["documents"], res["metadatas"])
        _CACHE[collection] = (count, idx)
    return _CACHE[collection][1].search(query, k, source_filter=source_filter)
