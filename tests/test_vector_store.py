import uuid

import chromadb

from app.documents import Chunk
from app.vector_store import VectorStore


def store():
    # a fresh in-memory database per test
    return VectorStore(client=chromadb.EphemeralClient(settings=chromadb.Settings(allow_reset=True)))


def chunk(cid):
    return Chunk(id=cid, doc_id=cid.split("#")[0], title="t", section="", text=f"text {uuid.uuid4()}")


def test_search_returns_nearest_by_cosine():
    s = store()
    s.reset()
    s.add([chunk("a#0"), chunk("b#0")], [[1.0, 0.0], [0.0, 1.0]])
    hits = s.search([0.9, 0.1], k=2)
    assert [h[0] for h in hits] == ["a#0", "b#0"]
    assert hits[0][1] > hits[1][1]


def test_empty_store_returns_nothing():
    s = store()
    s.reset()
    assert s.search([1.0, 0.0]) == []
