"""
Where does the correct page rank for a given question? (diagnostic for retrieval misses)

    python rank_check.py "When not blockchain?" "BCT Unit5.pdf" 64
    python rank_check.py "When should I use a database instead of blockchain?" "BCT Unit5.pdf" 64 10
    python rank_check.py "your question" "BCT Unit5.pdf" 60,2        # several valid pages, comma-separated

The last argument (optional) is how many results to fetch (default 10).
"""
import sys

from backend.src.retrieve import retrieve


def main():
    if len(sys.argv) < 4:
        print('Usage: python rank_check.py "<question>" "<pdf file name>" <page[,page...]> [k]')
        return
    query, source = sys.argv[1], sys.argv[2]
    pages = [int(p) for p in sys.argv[3].split(",")]
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 10

    results = retrieve(query, k=k)
    found = None
    for rank, r in enumerate(results, start=1):
        hit = r["source"] == source and r["page"] in pages
        if hit and found is None:
            found = rank
        print(f"{rank:>2}. distance={r['distance']:.3f}  {r['source']} p.{r['page']}" + ("   <== expected" if hit else ""))
    print()
    print(f"Expected page found at rank {found}." if found else f"Expected page NOT in the top {k}.")


if __name__ == "__main__":
    main()