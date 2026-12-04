import pytest

from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase
from app.retrieval import Retriever, reciprocal_rank_fusion

DOCS = [
    Document("doc-1", "Runbook: ledger-sync", "# Runbook: ledger-sync\n\nledger-sync exposes port 8080 and uses Redis.\n"),
    Document("doc-2", "Runbook: billing-api", "# Runbook: billing-api\n\nbilling-api exposes port 9090 and uses Spanner.\n"),
    Document("doc-3", "Lisbon office: remote work policy", "# Lisbon\n\nup to 3 remote days per week\n"),
]


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    kb = KnowledgeBase(tmp_path_factory.mktemp("idx")).build(chunk_corpus(DOCS), HashEmbedder())
    return Retriever(kb, HashEmbedder())


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion({"a": ["x", "y", "z"], "b": ["y", "x", "w"]})
    assert [i for i, _, _ in fused][:2] in (["x", "y"], ["y", "x"])
    assert fused[-1][0] in ("z", "w")
    assert fused[0][2] == {"a": 1, "b": 2} or fused[0][2] == {"a": 2, "b": 1}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_finds_the_right_doc(retriever, mode):
    hits = retriever.search("what port does billing-api use", k=2, mode=mode)
    assert hits[0].doc_id == "doc-2"


def test_hybrid_reports_ranks_from_both(retriever):
    hit = retriever.search("remote days Lisbon", k=1)[0]
    assert hit.doc_id == "doc-3" and set(hit.sources) == {"bm25", "dense"}


def test_unknown_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")
