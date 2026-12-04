import pytest

from app.documents import Document, chunk_corpus
from app.embeddings import HashEmbedder
from app.knowledge_base import KnowledgeBase
from app.retrieval import Retriever, reciprocal_rank_fusion, score_fusion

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


def test_score_fusion_prefers_items_strong_in_both_lists():
    scored = {"bm25": [("x", 10.0), ("y", 9.0), ("z", 1.0)],
              "dense": [("z", 0.90), ("y", 0.85), ("x", 0.30)]}
    fused = score_fusion(scored, alpha=0.5)
    assert fused[0][0] == "y"
    assert fused[0][2] == {"bm25": 2, "dense": 2}


def test_score_fusion_alpha_moves_weight_between_lists():
    scored = {"bm25": [("x", 10.0), ("z", 1.0)], "dense": [("z", 0.9), ("x", 0.3)]}
    assert score_fusion(scored, alpha=0.9)[0][0] == "x"
    assert score_fusion(scored, alpha=0.1)[0][0] == "z"


@pytest.mark.parametrize("fusion", ["rrf", "score"])
def test_both_fusions_work_end_to_end(retriever, fusion):
    retriever.fusion = fusion
    assert retriever.search("billing-api port", k=1)[0].doc_id == "doc-2"
    retriever.fusion = "score"
