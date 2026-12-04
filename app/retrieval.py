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


class Retriever:
    def __init__(self, kb, embedder, candidates=30):
        self.kb, self.embedder, self.candidates = kb, embedder, candidates

    def bm25(self, query, k):
        return [cid for cid, _ in self.kb.bm25.search(query, k)]

    def dense(self, query, k):
        return [cid for cid, _ in self.kb.vectors.search(self.embedder.embed_query(query), k)]

    def search(self, query, k=5, mode="hybrid"):
        """Return the top `k` chunks for `query`. mode: "bm25", "dense" or "hybrid"."""
        n = max(self.candidates, k)
        if mode == "bm25":
            rankings = {"bm25": self.bm25(query, n)}
        elif mode == "dense":
            rankings = {"dense": self.dense(query, n)}
        elif mode == "hybrid":
            rankings = {"bm25": self.bm25(query, n), "dense": self.dense(query, n)}
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        fused = reciprocal_rank_fusion(rankings)[:k]
        return [Hit(cid, self.kb.chunks[cid].doc_id, score, sources) for cid, score, sources in fused]
