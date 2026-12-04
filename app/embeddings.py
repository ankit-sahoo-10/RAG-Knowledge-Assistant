"""Text embedders.

`GeminiEmbedder` is used for real indexing. `HashEmbedder` needs no network
and is used in tests and for quick local runs.
"""

import hashlib
import math

from app.bm25 import tokenize


def normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashEmbedder:
    """Feature hashing of word unigrams and bigrams into a fixed-size vector."""

    def __init__(self, dim=256):
        self.dim = dim

    def _embed(self, text):
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        for gram in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
            h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) else -1.0
        return normalize(vec)

    def embed_documents(self, texts, progress=None):
        out = [self._embed(t) for t in texts]
        if progress:
            progress(len(out), len(texts))
        return out

    def embed_query(self, text):
        return self._embed(text)


class GeminiEmbedder:
    """Embeddings from the Gemini API, batched and retried on rate limits."""

    BATCH = 100  # the API accepts up to 100 texts per request

    def __init__(self, api_key, model="gemini-embedding-001", dim=768, client=None, max_retries=6,
                 sleep=None):
        import time

        from google import genai

        self.client = client or genai.Client(api_key=api_key)
        self.model, self.dim, self.max_retries = model, dim, max_retries
        self.sleep = sleep or time.sleep

    def _call(self, texts, task_type):
        from google.genai import errors, types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                result = self.client.models.embed_content(model=self.model, contents=texts, config=config)
                # vectors below 3072 dims are not normalized by the API
                return [normalize(e.values) for e in result.embeddings]
            except errors.APIError as exc:
                if exc.code not in (429, 500, 503) or attempt == self.max_retries:
                    raise
                self.sleep(delay)
                delay = min(delay * 2, 60.0)

    def embed_documents(self, texts, progress=None):
        out = []
        for start in range(0, len(texts), self.BATCH):
            out.extend(self._call(texts[start:start + self.BATCH], "RETRIEVAL_DOCUMENT"))
            if progress:
                progress(len(out), len(texts))
        return out

    def embed_query(self, text):
        return self._call([text], "RETRIEVAL_QUERY")[0]


def make_embedder(settings):
    if settings.embedder == "hash":
        return HashEmbedder()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (or use EMBEDDER=hash for offline runs)")
    return GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)
