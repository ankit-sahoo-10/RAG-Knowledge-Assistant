"""Text embedders.

`LocalEmbedder` (all-MiniLM-L6-v2 through ONNX, bundled with ChromaDB) is the
default: it runs on CPU and has no quota. `GeminiEmbedder` uses the Gemini
embedding API, which suits a paid key (the free tier allows 1,000 texts per
day). `HashEmbedder` needs nothing and is used in tests.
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


def retry_after(exc):
    """Seconds the API asked us to wait (RetryInfo.retryDelay like "27s"), if any."""
    details = exc.details.get("error", {}).get("details", []) if isinstance(exc.details, dict) else []
    for item in details:
        delay = str(item.get("retryDelay", ""))
        if delay.endswith("s"):
            try:
                return float(delay[:-1]) + 1.0
            except ValueError:
                pass
    return None


class GeminiEmbedder:
    """Embeddings from the Gemini API, batched and retried on rate limits."""

    BATCH = 100  # the API accepts up to 100 texts per request

    def __init__(self, api_key, model="gemini-embedding-001", dim=768, client=None, max_retries=12,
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
                self.sleep(retry_after(exc) or delay)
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


class LocalEmbedder:
    """all-MiniLM-L6-v2 (384 dims) run locally with onnxruntime."""

    def __init__(self, batch=256, threads=0):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self.model = ONNXMiniLM_L6_V2()
        self.batch = batch
        if threads:
            self._limit_threads(threads)
        # The library pads every input to 256 tokens so it can batch them. Mean
        # pooling ignores padding, so a single query can skip it: same vector,
        # far less work. This second instance shares the ONNX session.
        self.query_model = ONNXMiniLM_L6_V2()
        self.query_model.__dict__["model"] = self.model.model
        self.query_model.tokenizer.no_padding()

    def _limit_threads(self, threads):
        """onnxruntime starts one thread per host core for every inference. In a
        container with a CPU quota, many concurrent requests then oversubscribe
        the CPUs badly, so the server caps threads per inference."""
        import os

        import onnxruntime as ort

        m = self.model
        m._download_model_if_not_exists()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        path = os.path.join(m.DOWNLOAD_PATH, m.EXTRACTED_FOLDER_NAME, "model.onnx")
        # replaces the library's lazily created session (a cached_property)
        m.__dict__["model"] = ort.InferenceSession(path, sess_options=options,
                                                   providers=["CPUExecutionProvider"])

    def embed_documents(self, texts, progress=None):
        out = []
        for start in range(0, len(texts), self.batch):
            out.extend(normalize([float(x) for x in v]) for v in self.model(texts[start:start + self.batch]))
            if progress:
                progress(len(out), len(texts))
        return out

    def embed_query(self, text):
        return normalize([float(x) for x in self.query_model([text])[0]])


def make_embedder(settings, indexing=False):
    if settings.embedder == "hash":
        return HashEmbedder()
    if settings.embedder == "local":
        return LocalEmbedder(threads=0 if indexing else settings.embed_threads)
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (or use EMBEDDER=hash for offline runs)")
    return GeminiEmbedder(settings.gemini_api_key, settings.embed_model, settings.embed_dim)


class CachedEmbedder:
    """Wraps an embedder and keeps document vectors in a JSON-lines file keyed
    by a hash of the model name and the text, so re-indexing an unchanged
    corpus costs no API calls."""

    SAVE_EVERY = 100

    def __init__(self, inner, path, key=""):
        import json
        import os

        self.inner, self.path, self.key = inner, path, key
        self.cache = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["k"]] = row["v"]

    def _key(self, text):
        return hashlib.sha256(f"{self.key}\n{text}".encode()).hexdigest()

    def embed_documents(self, texts, progress=None):
        import json

        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.cache]
        done = len(texts) - len(missing)
        # embed and save in slices so an interrupted run keeps what it paid for
        for start in range(0, len(missing), self.SAVE_EVERY):
            part = missing[start:start + self.SAVE_EVERY]
            vectors = self.inner.embed_documents([texts[i] for i in part])
            with open(self.path, "a") as f:
                for i, vec in zip(part, vectors):
                    self.cache[keys[i]] = vec
                    f.write(json.dumps({"k": keys[i], "v": vec}) + "\n")
            done += len(part)
            if progress:
                progress(done, len(texts))
        if progress and not missing:
            progress(len(texts), len(texts))
        return [self.cache[k] for k in keys]

    def embed_query(self, text):
        return self.inner.embed_query(text)


class QueryCache:
    """LRU cache in front of an embedder's embed_query; repeated questions skip the model."""

    def __init__(self, inner, size=2048):
        from collections import OrderedDict
        from threading import Lock

        self.inner, self.size = inner, size
        self.items, self.lock = OrderedDict(), Lock()
        self.hits = self.misses = 0

    def embed_query(self, text):
        key = " ".join(text.lower().split())
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                self.hits += 1
                return self.items[key]
            self.misses += 1
        vec = self.inner.embed_query(text)
        with self.lock:
            self.items[key] = vec
            if len(self.items) > self.size:
                self.items.popitem(last=False)
        return vec

    def embed_documents(self, texts, progress=None):
        return self.inner.embed_documents(texts, progress=progress)
