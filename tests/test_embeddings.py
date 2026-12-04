from app.embeddings import HashEmbedder


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_hash_embedder_is_deterministic_and_normalized():
    e = HashEmbedder(dim=64)
    a, b = e.embed_documents(["port of ledger-sync", "port of ledger-sync"])
    assert a == b
    assert abs(dot(a, a) - 1.0) < 1e-9


def test_similar_texts_score_higher():
    e = HashEmbedder()
    q = e.embed_query("ledger-sync port")
    near, far = e.embed_documents(["ledger-sync listens on port 8080", "parental leave in Lisbon"])
    assert dot(q, near) > dot(q, far)
