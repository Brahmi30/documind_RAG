"""
End-to-end answer evaluation (calls the LLM, so it uses your Groq quota).

Main question it answers: for questions that are NOT answerable from the PDFs,
does the system say "I don't know", or does it make something up?

    python -m eval.run_answers                       # unanswerable questions only (default)
    python -m eval.run_answers --which all           # also run the answerable ones
    python -m eval.run_answers --which answerable --sleep 10 --out eval/answers_answerable.json
    python -m eval.run_answers --collection documind_400

Everything is saved to the --out file so you can grade answers by hand.
Automatic checks are only a first pass: a human must still read the answers.
"""
import argparse
import json
import time

from backend.src import config
from backend.src.ask import answer


def abstained(text: str) -> bool:
    return text.strip().lower().replace("’", "'").startswith("i don't know")


def expected_pages(q):
    page = q.get("page")
    return page if isinstance(page, list) else [page]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval/questions.json")
    ap.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    ap.add_argument("--which", choices=["unanswerable", "answerable", "all"], default="unanswerable")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between calls (rate limits)")
    ap.add_argument("--out", default="eval/answers_report.json")
    args = ap.parse_args()

    with open(args.file, encoding="utf-8") as f:
        questions = json.load(f)

    report = []
    for q in questions:
        is_answerable = q.get("answerable", True)
        if args.which == "unanswerable" and is_answerable:
            continue
        if args.which == "answerable" and not is_answerable:
            continue

        try:
            out = answer(q["question"], collection=args.collection)
            error = None
        except Exception as e:  # e.g. rate limit; keep going
            out, error = {"answer": "", "citations": []}, str(e)

        rec = {
            "question": q["question"],
            "answerable": is_answerable,
            "answer": out["answer"],
            "citations": out["citations"],
            "abstained": abstained(out["answer"]) if not error else None,
            "error": error,
        }
        if is_answerable:
            pages = expected_pages(q)
            rec["expected"] = {"source": q.get("source"), "page": q.get("page")}
            rec["cited_expected_page"] = any(
                c["source"] == q.get("source") and c["page"] in pages
                for c in out["citations"]
            )
        report.append(rec)
        time.sleep(args.sleep)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ---------- summary ----------
    un = [r for r in report if not r["answerable"] and not r["error"]]
    if un:
        ok = sum(r["abstained"] for r in un)
        print(f"\nUNANSWERABLE: abstained on {ok}/{len(un)}")
        print("Answered anyway (read each one: is it from the PDFs, or made up?):")
        for r in un:
            if not r["abstained"]:
                print(f"\n  Q: {r['question']}")
                print(f"  A: {r['answer'][:400]}")
                print(f"  cited: {[(c['source'], c['page']) for c in r['citations']]}")

    an = [r for r in report if r["answerable"] and not r["error"]]
    if an:
        wrongly_abstained = sum(r["abstained"] for r in an)
        cited_ok = sum(r["cited_expected_page"] for r in an)
        print(f"\nANSWERABLE ({len(an)}): wrongly said 'I don't know' on {wrongly_abstained}; "
              f"cited an expected page on {cited_ok}")
        print("Answer correctness still needs a manual read of the report file.")

    errors = [r for r in report if r["error"]]
    if errors:
        print(f"\n{len(errors)} question(s) failed (often rate limits). Re-run with a larger --sleep.")
    print(f"\nFull report saved to {args.out}")


if __name__ == "__main__":
    main()