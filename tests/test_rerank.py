import json
from types import SimpleNamespace

from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase
from app.rerank import CoverageReranker, GeminiReranker
from app.retrieval import Hit

DOCS = [
    Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync listens on port 8080.\n"),
    Document("doc-2", "Postmortem INC-1", "# Postmortem INC-1\n\nledger-sync failed after a DNS change.\n"),
]


def kb(tmp_path):
    return KnowledgeBase(tmp_path).build(chunk_corpus(DOCS), HashEmbedder())


def test_coverage_reranker_prefers_chunk_with_more_query_terms(tmp_path):
    hits = [Hit("doc-2#0", "doc-2", 1.0, {}), Hit("doc-1#0", "doc-1", 0.9, {})]
    out = CoverageReranker(kb(tmp_path)).rerank("ledger-sync port", hits, k=2)
    assert [h.doc_id for h in out] == ["doc-1", "doc-2"]


def test_gemini_reranker_follows_model_order_and_keeps_the_rest(tmp_path):
    reply = SimpleNamespace(text=json.dumps({"order": [1, 7]}))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: reply))
    hits = [Hit("doc-1#0", "doc-1", 1.0, {}), Hit("doc-2#0", "doc-2", 0.5, {})]
    out = GeminiReranker(kb(tmp_path), client, "m").rerank("why did ledger-sync fail", hits, k=2)
    assert [h.doc_id for h in out] == ["doc-2", "doc-1"]
