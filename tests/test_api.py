import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.answer import GeminiAnswerer
from app.config import Settings
from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase
from app.main import app
from app.pipeline import RAGPipeline

DOCS = [
    Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync listens on port 8080.\n"),
    Document("doc-2", "Lisbon office: remote work policy", "# Lisbon\n\nup to 3 remote days per week\n"),
]


class FakeModels:
    def __init__(self):
        self.reply = {"answer": "ledger-sync listens on port 8080 [1].", "answerable": True, "citations": [1]}
        self.fail = False

    def generate_content(self, **kw):
        if self.fail:
            raise RuntimeError("429 quota")
        return SimpleNamespace(text=json.dumps(self.reply))


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    kb = KnowledgeBase(tmp_path_factory.mktemp("idx")).build(chunk_corpus(DOCS), HashEmbedder())
    models = FakeModels()
    answerer = GeminiAnswerer(SimpleNamespace(models=models), "m")
    app.state.pipeline = RAGPipeline(kb, HashEmbedder(), answerer, Settings())
    with TestClient(app) as client:
        yield client, models


def test_health(ctx):
    client, _ = ctx
    assert client.get("/health").json() == {"status": "ok", "chunks": 2, "llm": True}


def test_search(ctx):
    client, _ = ctx
    body = client.post("/search", json={"query": "ledger-sync port", "k": 1}).json()
    assert body["results"][0]["doc_id"] == "doc-1"


def test_search_validates_input(ctx):
    client, _ = ctx
    assert client.post("/search", json={"query": "", "k": 1}).status_code == 422
    assert client.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_ask_returns_grounded_answer_with_sources(ctx):
    client, models = ctx
    body = client.post("/ask", json={"question": "Which port does ledger-sync use?"}).json()
    assert body["answer"] == "ledger-sync listens on port 8080 [1]."
    assert body["citations"] == [1] and body["sources"][0]["doc_id"] == "doc-1"
    assert body["grounding"]["grounded"] is True
    assert set(body["timings"]) == {"retrieval_ms", "generation_ms", "total_ms"}


def test_ask_refuses_unsupported_answer(ctx):
    client, models = ctx
    models.reply = {"answer": "It listens on port 9999 [1].", "answerable": True, "citations": [1]}
    body = client.post("/ask", json={"question": "Which port does ledger-sync use?"}).json()
    assert body["answerable"] is False and body["grounding"]["unsupported"] == ["9999"]


def test_ask_reports_llm_outage(ctx):
    client, models = ctx
    models.fail = True
    resp = client.post("/ask", json={"question": "anything"})
    models.fail = False
    assert resp.status_code == 503


def test_metrics_endpoint_tracks_requests(ctx):
    client, _ = ctx
    client.get("/health")
    snap = client.get("/metrics").json()
    assert snap["/health"]["requests"] >= 1 and snap["/health"]["p50_ms"] is not None
