"""The on-disk index: chunk texts, the BM25 index and the Chroma vectors."""

import json
from dataclasses import asdict
from pathlib import Path

from app.bm25 import BM25Index
from app.documents import Chunk, chunk_context
from app.vector_store import VectorStore


class KnowledgeBase:
    def __init__(self, index_dir, dense_search="exact"):
        self.dir = Path(index_dir)
        self.dense_search = dense_search
        self.chunks = {}
        self.bm25 = BM25Index()
        self.vectors = None

    @property
    def ready(self):
        return bool(self.chunks)

    def load(self):
        if not (self.dir / "chunks.json").exists():
            return self
        rows = json.loads((self.dir / "chunks.json").read_text())
        self.chunks = {r["id"]: Chunk(**r) for r in rows}
        self.bm25 = BM25Index.load(self.dir / "bm25.json")
        self.vectors = VectorStore(str(self.dir / "chroma"), search=self.dense_search)
        return self

    def build(self, chunks, embedder, progress=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        texts = [chunk_context(c) for c in chunks]

        self.bm25 = BM25Index().build(zip((c.id for c in chunks), texts))
        self.bm25.save(self.dir / "bm25.json")

        vectors = embedder.embed_documents(texts, progress=progress)
        self.vectors = VectorStore(str(self.dir / "chroma"), search=self.dense_search)
        self.vectors.reset()
        self.vectors.add(chunks, vectors)

        # written last: its presence marks a complete index
        (self.dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks]))
        self.chunks = {c.id: c for c in chunks}
        return self
