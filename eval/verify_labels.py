"""
Check that the labelled pages really contain the "evidence" quote.
Catches wrong page numbers (LLMs often guess them) BEFORE they corrupt your evaluation.

Each answerable question needs an "evidence" field (a short quote from the slide):
  {"question": "...", "source": "BCT Unit5.pdf", "page": [60, 2], "evidence": "exact words from the slide"}

    python -m eval.verify_labels --file eval/questions_heldout.json
    python -m eval.verify_labels --file eval/questions.json --collection documind_800

Result per question:
  OK        the quote was found on a labelled page
  PARTIAL   most words found, but not the exact phrase: open that page and check by eye
  NOT FOUND the quote is not on any labelled page: the label (or the quote) is wrong
  NO TEXT   the labelled page has no stored text (image-only slide? wrong file name?)
"""
import argparse
import json
import re

from backend.src import config
from backend.src.ingest import get_collection


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def page_text(col, source: str, page: int) -> str:
    res = col.get(where={"$and": [{"source": source}, {"page": page}]})
    return " ".join(res["documents"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval/questions.json")
    ap.add_argument("--collection", default="documind_800")
    args = ap.parse_args()

    with open(args.file, encoding="utf-8") as f:
        questions = json.load(f)
    col = get_collection(args.collection)

    counts = {"OK": 0, "PARTIAL": 0, "NOT FOUND": 0, "NO TEXT": 0, "NO EVIDENCE": 0}
    for q in questions:
        if not q.get("answerable", True):
            continue
        pages = q["page"] if isinstance(q["page"], list) else [q["page"]]
        evidence = norm(q.get("evidence", ""))
        if not evidence:
            status, where = "NO EVIDENCE", ""
        else:
            texts = {p: norm(page_text(col, q["source"], p)) for p in pages}
            if not any(texts.values()):
                status, where = "NO TEXT", ""
            else:
                status, where = "NOT FOUND", ""
                words = set(evidence.split())
                best_share = 0.0
                for p, t in texts.items():
                    if evidence in t:
                        status, where = "OK", f" (p.{p})"
                        break
                    share = len(words & set(t.split())) / max(len(words), 1)
                    if share > best_share:
                        best_share, where = share, f" (p.{p}, {share:.0%} of words)"
                if status != "OK" and best_share >= 0.8:
                    status = "PARTIAL"
                elif status != "OK":
                    where = ""
        counts[status] += 1
        print(f"{status:<11}{where:<28} {q['question'][:70]}")

    print("\n" + "  ".join(f"{k}: {v}" for k, v in counts.items() if v))


if __name__ == "__main__":
    main()