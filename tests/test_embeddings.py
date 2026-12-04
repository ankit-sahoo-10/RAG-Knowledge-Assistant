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


class FakeModels:
    def __init__(self, fail_times=0):
        self.calls, self.fail_times = [], fail_times

    def embed_content(self, model, contents, config):
        from types import SimpleNamespace

        from google.genai import errors

        self.calls.append((len(contents), config.task_type))
        if self.fail_times:
            self.fail_times -= 1
            raise errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])


def gemini(models):
    from types import SimpleNamespace

    from app.embeddings import GeminiEmbedder

    return GeminiEmbedder("k", client=SimpleNamespace(models=models), sleep=lambda s: None)


def test_gemini_embedder_batches_by_100_and_normalizes():
    models = FakeModels()
    vecs = gemini(models).embed_documents(["t"] * 250)
    assert [n for n, _ in models.calls] == [100, 100, 50]
    assert vecs[0] == [0.6, 0.8]
    assert models.calls[0][1] == "RETRIEVAL_DOCUMENT"


def test_gemini_embedder_retries_rate_limits():
    models = FakeModels(fail_times=2)
    assert gemini(models).embed_query("q") == [0.6, 0.8]
    assert len(models.calls) == 3 and models.calls[-1][1] == "RETRIEVAL_QUERY"
