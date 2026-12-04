"""Retrieve chunks with BM25, embeddings, or both fused with reciprocal rank fusion."""

from dataclasses import dataclass


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    sources: dict  # retriever name -> rank (1-based) in that retriever's list


def reciprocal_rank_fusion(rankings, k=60, weights=None):
    """Fuse ranked id lists: score(id) = sum over lists of weight / (k + rank)."""
    weights = weights or {}
    scores, ranks = {}, {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for rank, item in enumerate(ids, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
            ranks.setdefault(item, {})[name] = rank
    ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [(i, scores[i], ranks[i]) for i in ordered]


def _min_max(scored):
    if not scored:
        return {}
    hi, lo = max(s for _, s in scored), min(s for _, s in scored)
    return {i: (s - lo) / ((hi - lo) or 1.0) for i, s in scored}


def score_fusion(scored, alpha=0.5):
    """Fuse BM25 and dense lists by a weighted sum of min-max normalized scores.

    Unlike rank fusion this uses how far apart the scores are, not just their
    order. alpha=0.5 was chosen on eval/dev_questions.jsonl.
    """
    bm25, dense = _min_max(scored.get("bm25", [])), _min_max(scored.get("dense", []))
    scores = {i: alpha * bm25.get(i, 0.0) + (1 - alpha) * dense.get(i, 0.0) for i in set(bm25) | set(dense)}
    ranks = {}
    for name, items in scored.items():
        for rank, (item, _) in enumerate(items, start=1):
            ranks.setdefault(item, {})[name] = rank
    ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [(i, scores[i], ranks[i]) for i in ordered]


class Retriever:
    def __init__(self, kb, embedder, candidates=30, fusion="score", alpha=0.5, reranker=None, rerank_depth=20):
        self.kb, self.embedder, self.candidates = kb, embedder, candidates
        self.fusion, self.alpha = fusion, alpha
        self.reranker, self.rerank_depth = reranker, rerank_depth

    def bm25(self, query, k):
        return self.kb.bm25.search(query, k)

    def dense(self, query, k):
        return self.kb.vectors.search(self.embedder.embed_query(query), k)

    def search(self, query, k=5, mode="hybrid"):
        """Return the top `k` chunks for `query`. mode: "bm25", "dense" or "hybrid"."""
        n = max(self.candidates, k)
        if mode == "bm25":
            scored = {"bm25": self.bm25(query, n)}
        elif mode == "dense":
            scored = {"dense": self.dense(query, n)}
        elif mode == "hybrid":
            scored = {"bm25": self.bm25(query, n), "dense": self.dense(query, n)}
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        if mode == "hybrid" and self.fusion == "score":
            fused = score_fusion(scored, self.alpha)
        else:
            fused = reciprocal_rank_fusion({name: [i for i, _ in items] for name, items in scored.items()})
        hits = [Hit(cid, self.kb.chunks[cid].doc_id, score, sources) for cid, score, sources in fused]
        if self.reranker:
            return self.reranker.rerank(query, hits[:max(self.rerank_depth, k)], k)
        return hits[:k]
