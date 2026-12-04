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


def test_exact_and_hnsw_agree_on_a_small_store():
    import random

    rng = random.Random(1)
    vecs = []
    for _ in range(200):
        v = [rng.gauss(0, 1) for _ in range(16)]
        n = sum(x * x for x in v) ** 0.5
        vecs.append([x / n for x in v])
    s = store()
    s.reset()
    s.add([chunk(f"d{i}#0") for i in range(200)], vecs)
    q = vecs[17]
    s.search_mode = "exact"
    exact = s.search(q, k=5)
    assert exact[0][0] == "d17#0" and abs(exact[0][1] - 1.0) < 1e-5
    s.search_mode = "hnsw"
    assert s.search(q, k=1)[0][0] == "d17#0"
