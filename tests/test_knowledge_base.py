from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase

DOCS = [
    Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync uses port 8080.\n"),
    Document("doc-2", "Lisbon office: remote work policy", "# Lisbon\n\nup to 3 remote days per week\n"),
]


def test_build_then_load_from_disk(tmp_path):
    KnowledgeBase(tmp_path).build(chunk_corpus(DOCS), HashEmbedder())
    kb = KnowledgeBase(tmp_path).load()
    assert kb.ready and set(kb.chunks) == {"doc-1#0", "doc-2#0"}
    assert kb.bm25.search("ledger-sync port")[0][0] == "doc-1#0"
    assert kb.vectors.count() == 2


def test_missing_index_is_not_ready(tmp_path):
    assert not KnowledgeBase(tmp_path / "nothing").load().ready
