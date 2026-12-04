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

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)
