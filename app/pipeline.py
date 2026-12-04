"""Question answering pipeline: retrieve, re-rank, answer, check grounding."""

import logging
import time

from app.grounding import enforce
from app.rerank import CoverageReranker, GeminiReranker
from app.retrieval import Retriever

log = logging.getLogger("rag")


class LLMUnavailable(Exception):
    pass


class RAGPipeline:
    def __init__(self, kb, embedder, answerer=None, settings=None, llm_client=None):
        self.kb, self.answerer, self.settings = kb, answerer, settings
        reranker = None
        if settings.rerank == "coverage":
            reranker = CoverageReranker(kb)
        elif settings.rerank == "gemini" and llm_client is not None:
            reranker = GeminiReranker(kb, llm_client, settings.gemini_model)
        self.retriever = Retriever(kb, embedder, fusion=settings.fusion, alpha=settings.fusion_alpha,
                                   reranker=reranker)

    def search(self, query, k=None, mode="hybrid"):
        return self.retriever.search(query, k=k or self.settings.top_k, mode=mode)

    def ask(self, question, k=None):
        timings = {}
        start = time.perf_counter()
        hits = self.search(question, k)
        timings["retrieval_ms"] = round(1000 * (time.perf_counter() - start), 1)

        if self.answerer is None:
            raise LLMUnavailable("no GEMINI_API_KEY configured")
        t = time.perf_counter()
        try:
            answer = self.answerer.answer(question, hits, self.kb)
        except Exception as exc:  # quota, network, malformed output
            log.warning("answer generation failed: %s", exc)
            raise LLMUnavailable(str(exc)) from exc
        timings["generation_ms"] = round(1000 * (time.perf_counter() - t), 1)

        answer, report = enforce(answer, self.kb)
        timings["total_ms"] = round(1000 * (time.perf_counter() - start), 1)
        return answer, report, timings
