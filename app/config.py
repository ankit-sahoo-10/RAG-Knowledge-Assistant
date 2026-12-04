"""Settings read from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")
    gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    # "local" (all-MiniLM-L6-v2 on CPU), "gemini" (embedding API) or "hash" (tests)
    embedder: str = os.environ.get("EMBEDDER", "local")
    embed_model: str = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
    embed_dim: int = int(os.environ.get("EMBED_DIM", "768"))
    # onnxruntime threads per query embedding. Short queries are fastest on one
    # thread; more threads spin and compete with numpy and other requests.
    # Bulk indexing always uses every core.
    embed_threads: int = int(os.environ.get("EMBED_THREADS", "1"))
    corpus_dir: str = os.environ.get("CORPUS_DIR", "data/corpus")
    index_dir: str = os.environ.get("INDEX_DIR", "data/index")
    chunk_size: int = int(os.environ.get("CHUNK_SIZE", "120"))  # words
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", "30"))
    dense_search: str = os.environ.get("DENSE_SEARCH", "exact")  # "exact" or "hnsw"
    top_k: int = int(os.environ.get("TOP_K", "5"))
    fusion: str = os.environ.get("FUSION", "score")  # "score" or "rrf"
    fusion_alpha: float = float(os.environ.get("FUSION_ALPHA", "0.5"))  # weight of BM25
    rerank: str = os.environ.get("RERANK", "coverage")  # "coverage", "gemini" or "none"


settings = Settings()
