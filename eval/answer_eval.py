"""End-to-end answer evaluation with Gemini.

For answerable questions it checks that the answer contains the expected fact
and cites the source document. For questions the knowledge base cannot answer
it checks that the assistant declines. Results are saved after every call, so
a run stopped by the free-tier quota resumes where it left off.

    python -m eval.answer_eval --n 15
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from app.config import settings
from app.main import build_pipeline
from app.metrics import percentile
from app.pipeline import LLMUnavailable


FILLER = {"a", "an", "the", "of", "is", "to", "for", "and", "per", "up", "was", "were", "with", "on", "in"}


def words(text):
    tokens = (w.strip(".-") for w in re.findall(r"[a-z0-9#_.-]+", text.lower()))
    return [w.rstrip("s") if len(w) > 3 else w for w in tokens if w and w not in FILLER]


def contains_answer(answer, expected):
    """The expected fact is present when every number or identifier in it appears
    in the answer and at least 75% of its other words do. This accepts rewording
    like "the daily travel allowance is 55 EUR" for "a daily allowance of 55 EUR"."""
    got = set(words(answer.replace("[", " ").replace("]", " ")))
    want = words(expected)
    if not want:
        return False
    key = [w for w in want if any(ch.isdigit() for ch in w) or "-" in w or "_" in w or w.startswith("#")]
    if any(k not in got for k in key):
        return False
    return sum(1 for w in want if w in got) / len(want) >= 0.75


def run_one(pipeline, q):
    answer, report, timings = pipeline.ask(q["question"])
    cited_docs = [answer.sources[c - 1].doc_id for c in answer.citations]
    row = {"id": q["id"], "question": q["question"], "answer": answer.text, "raw": answer.raw_text,
           "answerable": answer.answerable,
           "grounded": report.grounded, "unsupported": [t for _, t in report.unsupported],
           "uncited": report.uncited_sentences, "cited_docs": cited_docs,
           "retrieved_docs": [h.doc_id for h in answer.sources], "ms": timings["total_ms"]}
    if "doc_id" in q:
        row.update(expected=q["answer"], doc_id=q["doc_id"],
                   cited_source=q["doc_id"] in cited_docs,
                   retrieved=q["doc_id"] in row["retrieved_docs"])
    else:
        row["declined"] = not answer.answerable
    return row


def summarize(rows):
    ans = [r for r in rows if "doc_id" in r]
    for r in ans:  # scored here so saved rows are re-scored if the check changes
        r["correct"] = r["answerable"] and contains_answer(r["answer"], r["expected"])
    neg = [r for r in rows if "doc_id" not in r]
    rate = lambda xs, key: round(sum(1 for x in xs if x[key]) / len(xs), 3) if xs else None
    blocked = [r for r in ans if r["unsupported"] or r["uncited"]]
    return {
        "answerable": len(ans), "unanswerable": len(neg),
        "accuracy": rate(ans, "correct"),
        "cites_source_doc": rate(ans, "cited_source"),
        "source_retrieved": rate(ans, "retrieved"),
        "declined_unanswerable": rate(neg, "declined"),
        "blocked_by_grounding_check": len(blocked),
        "wrong_but_shown": sum(1 for r in ans if r["answerable"] and not r["correct"]),
        "p50_ms": percentile([r["ms"] for r in rows], 50), "p95_ms": percentile([r["ms"] for r in rows], 95),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--unanswerable", default="eval/unanswerable.jsonl")
    parser.add_argument("--n", type=int, default=15, help="answerable questions to sample")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", default="eval/results/answers.jsonl")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds between calls (the free tier allows 15 per minute)")
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.questions)]
    sample = random.Random(args.seed).sample(questions, args.n)
    sample += [json.loads(line) for line in open(args.unanswerable)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done[row["id"]] = row

    pipeline = build_pipeline()
    print(f"model {settings.gemini_model}; {len(done)} cached, {len(sample) - len(done)} to run")
    with out.open("a") as f:
        for q in sample:
            if q["id"] in done:
                continue
            if args.delay:
                time.sleep(args.delay)
            try:
                row = run_one(pipeline, q)
            except LLMUnavailable as exc:
                print(f"stopped at {q['id']}: {str(exc)[:120]}")
                break
            done[q["id"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            ok = (row["answerable"] and contains_answer(row["answer"], row["expected"])) if "doc_id" in row \
                else row["declined"]
            mark = "ok " if ok else "BAD"
            print(f"{mark} {q['id']} {row['ms']:7.0f}ms  {row['answer'][:90]}")

    rows = [done[q["id"]] for q in sample if q["id"] in done]
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
