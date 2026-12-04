"""HTTP API for the knowledge assistant."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.answer import GeminiAnswerer
from app.config import settings
from app.embeddings import QueryCache, make_embedder
from app.knowledge_base import KnowledgeBase
from app.metrics import Metrics
from app.pipeline import LLMUnavailable, RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag.http")


def build_pipeline():
    kb = KnowledgeBase(settings.index_dir, settings.dense_search).load()
    client = answerer = None
    if settings.gemini_api_key:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
        answerer = GeminiAnswerer(client, settings.gemini_model)
    embedder = QueryCache(make_embedder(settings))
    pipeline = RAGPipeline(kb, embedder, answerer, settings, client)
    if kb.ready:
        pipeline.search("warm up")  # load the model and vectors now, not on the first request
    return pipeline


@asynccontextmanager
async def lifespan(app):
    if not hasattr(app.state, "pipeline"):
        app.state.pipeline = build_pipeline()
    yield


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)
metrics = Metrics()


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        ms = round(1000 * (time.perf_counter() - start), 1)
        metrics.record(request.url.path, ms, status)
        log.info("%s %s %d %.1fms", request.method, request.url.path, status, ms)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=50)
    mode: str = Field(default="hybrid", pattern="^(bm25|dense|hybrid)$")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


def source_view(n, hit, kb):
    chunk = kb.chunks[hit.chunk_id]
    return {"n": n, "doc_id": hit.doc_id, "chunk_id": hit.chunk_id, "title": chunk.title,
            "section": chunk.section, "score": round(hit.score, 4), "text": chunk.text}


def pipeline():
    p = app.state.pipeline
    if not p.kb.ready:
        raise HTTPException(503, "index not built; run python -m app.ingest")
    return p


@app.get("/health")
def health():
    p = app.state.pipeline
    return {"status": "ok" if p.kb.ready else "no_index", "chunks": len(p.kb.chunks),
            "llm": p.answerer is not None}


@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()


@app.post("/search")
async def search(req: SearchRequest):
    p = pipeline()
    hits = await run_in_threadpool(p.search, req.query, req.k, req.mode)
    return {"query": req.query, "results": [source_view(n, h, p.kb) for n, h in enumerate(hits, 1)]}


@app.post("/ask")
async def ask(req: AskRequest):
    p = pipeline()
    try:
        answer, report, timings = await run_in_threadpool(p.ask, req.question, req.k)
    except LLMUnavailable as exc:
        raise HTTPException(503, f"answer generation unavailable: {exc}") from exc
    return {
        "question": req.question,
        "answer": answer.text,
        "answerable": answer.answerable,
        "citations": answer.citations,
        "sources": [source_view(n, h, p.kb) for n, h in enumerate(answer.sources, 1)],
        "grounding": {"grounded": report.grounded, "uncited_sentences": report.uncited_sentences,
                      "unsupported": [t for _, t in report.unsupported],
                      "invalid_citations": report.invalid_citations},
        "timings": timings,
    }
