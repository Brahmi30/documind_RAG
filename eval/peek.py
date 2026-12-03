"""
Show the stored chunk text for one page of one PDF (what the AI actually receives).

    python peek.py "BCT Unit2.pdf" 15
    python peek.py "BCT unit1.pdf" 49 documind_400      # optional collection name
"""
import sys

from backend.src import config
from backend.src.ingest import get_collection


def main():
    if len(sys.argv) < 3:
        print('Usage: python peek.py "<pdf file name>" <page number> [collection]')
        return
    source, page = sys.argv[1], int(sys.argv[2])
    collection = sys.argv[3] if len(sys.argv) > 3 else config.DEFAULT_COLLECTION

    col = get_collection(collection)
    res = col.get(where={"$and": [{"source": source}, {"page": page}]})
    if not res["ids"]:
        print(f"No chunks found for {source!r} page {page} in '{collection}'. "
              "Check the exact file name (including capital letters) and the page number.")
        return
    for cid, doc in zip(res["ids"], res["documents"]):
        print(f"=== {cid} ===")
        print(doc)
        print()


if __name__ == "__main__":
    main()