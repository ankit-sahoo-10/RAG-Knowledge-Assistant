"""Measure retrieval quality on eval/questions.jsonl.

A question counts as found at k when any of the top k chunks comes from its
source document. Reports recall@1/5/10 and MRR for each retrieval configuration, overall and
per document type.

    python -m eval.retrieval_eval                       # test set
    python -m eval.retrieval_eval --questions eval/dev_questions.jsonl
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from app.config import settings
from app.embeddings import make_embedder
from app.knowledge_base import KnowledgeBase
from app.rerank import CoverageReranker
from app.retrieval import Retriever

KS = (1, 5, 10)


def first_rank(hits, doc_id):
    for rank, hit in enumerate(hits, start=1):
        if hit.doc_id == doc_id:
            return rank
    return None


def summarize(ranks):
    n = len(ranks) or 1
    out = {f"recall@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in KS}
    out["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)
    out["n"] = len(ranks)
    return out


CONFIGS = {
    # name: (mode, Retriever keyword arguments)
    "bm25": ("bm25", {}),
    "dense": ("dense", {}),
    "hybrid-rrf": ("hybrid", {"fusion": "rrf"}),
    "hybrid-score": ("hybrid", {"fusion": "score"}),
    "hybrid-score+rerank": ("hybrid", {"fusion": "score", "rerank": True}),
}


def evaluate(retriever, questions, name, mode, k=max(KS)):
    ranks, by_type, misses = [], defaultdict(list), []
    start = time.perf_counter()
    for q in questions:
        hits = retriever.search(q["question"], k=k, mode=mode)
        rank = first_rank(hits, q["doc_id"])
        ranks.append(rank)
        by_type[q["type"]].append(rank)
        if not rank or rank > 5:
            misses.append({"id": q["id"], "question": q["question"], "doc_id": q["doc_id"],
                           "got": [h.doc_id for h in hits[:5]]})
    elapsed = time.perf_counter() - start
    return {"config": name, "overall": summarize(ranks),
            "by_type": {t: summarize(r) for t, r in sorted(by_type.items())},
            "avg_ms": round(1000 * elapsed / max(len(questions), 1), 1), "misses": misses}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--out", default="eval/results/retrieval.json")
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.questions)]
    kb = KnowledgeBase(settings.index_dir, settings.dense_search).load()
    if not kb.ready:
        raise SystemExit("index not found; run python -m app.ingest first")
    embedder = make_embedder(settings)
    kb.vectors.search(embedder.embed_query("warm up"), 1)  # keep one-time loading out of the timings

    results = []
    for name in args.configs:
        mode, opts = CONFIGS[name][0], dict(CONFIGS[name][1])
        reranker = CoverageReranker(kb) if opts.pop("rerank", False) else None
        retriever = Retriever(kb, embedder, alpha=settings.fusion_alpha, reranker=reranker, **opts)
        results.append(evaluate(retriever, questions, name, mode))
    print(f"{'config':20} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6} {'ms/q':>7}")
    for r in results:
        o = r["overall"]
        print(f"{r['config']:20} {o['recall@1']:6.3f} {o['recall@5']:6.3f} {o['recall@10']:6.3f} "
              f"{o['mrr']:6.3f} {r['avg_ms']:7.1f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
