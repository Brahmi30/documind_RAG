"""
Retrieval evaluation (no LLM needed for answering, so it is cheap and fast).

Two kinds of questions in a questions file:

  Answerable:    {"question": "...", "source": "BCT Unit2.pdf", "page": 54}
                 "page" may be a LIST when several pages genuinely contain the answer:
                 {"question": "...", "source": "BCT Unit5.pdf", "page": [60, 2]}
  Unanswerable:  {"question": "...", "answerable": false}

Reports Hit@k, the distance of the correct chunk, answerable questions the threshold
would wrongly refuse, and how unanswerable questions fare against the threshold.

    python -m eval.run_eval --k 4
    python -m eval.run_eval --rewrite                  # expand short queries first (uses Groq)
    python -m eval.run_eval --hybrid                   # keyword (BM25) + vector search
    python -m eval.run_eval --file eval/questions_heldout.json
    python -m eval.run_eval --collection documind_400
"""
import argparse
import json
import statistics

from backend.src import config
from backend.src.retrieve import retrieve


def expected_pages(q):
    page = q["page"]
    return page if isinstance(page, list) else [page]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval/questions.json")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    ap.add_argument("--rewrite", action="store_true", help="expand short queries with the LLM")
    ap.add_argument("--hybrid", action="store_true", help="add keyword (BM25) search to vector search")
    args = ap.parse_args()

    with open(args.file, encoding="utf-8") as f:
        questions = json.load(f)

    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    thr = config.MAX_DISTANCE

    print(f"file={args.file}  collection={args.collection}  k={args.k}  "
          f"MAX_DISTANCE={thr}  rewrite={'ON' if args.rewrite else 'off'}  hybrid={'ON' if args.hybrid else 'off'}")

    hits, misses, correct_dists, wrongly_refused = 0, [], [], []
    for q in answerable:
        results = retrieve(q["question"], k=args.k, collection=args.collection, rewrite=args.rewrite, hybrid=args.hybrid)
        pages = expected_pages(q)
        matched = [
            r["distance"] for r in results
            if r["source"] == q["source"] and r["page"] in pages
        ]
        if matched:
            hits += 1
            best = min(matched)
            correct_dists.append(best)
            if best > thr:
                wrongly_refused.append((q["question"], best))
        else:
            misses.append((q["question"], results[0]["distance"]))

    if answerable:
        n = len(answerable)
        print(f"\nANSWERABLE ({n} questions)")
        print(f"  Hit@{args.k}: {hits}/{n} = {100 * hits / n:.1f}%")
        if correct_dists:
            print(
                f"  Distance of correct chunk: median={statistics.median(correct_dists):.3f}, "
                f"max={max(correct_dists):.3f}"
            )
        if wrongly_refused:
            print(f"  Correct chunk found but threshold would REFUSE ({len(wrongly_refused)}):")
            for text, d in wrongly_refused:
                print(f"    {d:.3f}  {text}")
        if misses:
            print(f"  Missed entirely ({len(misses)}), inspect these, they teach you the most:")
            for text, d in misses:
                print(f"    closest chunk {d:.3f}  {text}")

    if unanswerable:
        print(f"\nUNANSWERABLE ({len(unanswerable)} questions)")
        refused = 0
        for q in unanswerable:
            best = retrieve(q["question"], k=1, collection=args.collection, rewrite=args.rewrite, hybrid=args.hybrid)[0]["distance"]
            ok = best > thr
            refused += ok
            tag = "refused by threshold" if ok else "PASSES threshold -> prompt must catch it"
            print(f"  {best:.3f}  {tag}  |  {q['question']}")
        print(f"  Refused by threshold alone: {refused}/{len(unanswerable)}")

    if args.rewrite:
        from backend.src import rewrite as rw
        st = rw.STATS
        print(f"\nQUERY EXPANSION: attempted {st['attempts']}, succeeded {st['expanded']}")
        if st["fallbacks"]:
            print(f"  fell back to the original query: {st['fallbacks']}")
        if st["attempts"] == 0:
            print("  (no question was short enough to expand)")
        for original, expanded in st["examples"][:10]:
            print(f"  {original!r}  ->  {expanded!r}")


if __name__ == "__main__":
    main()