"""Chunk vectors in ChromaDB (cosine distance).

Chroma is the store. Search can go through its HNSW index ("hnsw") or through
an exact dot product over all vectors held in memory ("exact"). On this corpus
HNSW missed the true nearest chunk for several eval questions even with a
higher ef_search, while exact search over 5,600 vectors takes about a
millisecond, so exact is the default. HNSW is the option for much larger corpora.
"""

import chromadb
import numpy as np

COLLECTION = "kb_chunks"
# Chroma's default search depth (ef_search=10) misses true neighbours often enough
# to move recall between rebuilds of the same index. 100 is close to exact at
# this corpus size and still takes about a millisecond.
HNSW = {"space": "cosine", "ef_construction": 200, "ef_search": 100}


class VectorStore:
    def __init__(self, path=None, client=None, search="exact"):
        if client is None:
            settings = chromadb.Settings(anonymized_telemetry=False)
            client = (chromadb.PersistentClient(path=path, settings=settings) if path
                      else chromadb.EphemeralClient(settings=settings))
        self.client = client
        self.collection = self._open()
        self.search_mode = search
        self._ids, self._matrix = None, None

    def _open(self):
        return self.client.get_or_create_collection(COLLECTION, configuration={"hnsw": HNSW})

    def reset(self):
        self.client.delete_collection(COLLECTION)
        self.collection = self._open()
        self._ids, self._matrix = None, None

    def add(self, chunks, vectors, batch=1000):
        for start in range(0, len(chunks), batch):
            part = chunks[start:start + batch]
            self.collection.add(
                ids=[c.id for c in part],
                embeddings=vectors[start:start + batch],
                documents=[c.text for c in part],
                metadatas=[{"doc_id": c.doc_id, "title": c.title, "section": c.section} for c in part],
            )
        self._ids, self._matrix = None, None

    def count(self):
        return self.collection.count()

    def _load_matrix(self, page=2000):
        ids, vectors = [], []
        for offset in range(0, self.count(), page):
            got = self.collection.get(limit=page, offset=offset, include=["embeddings"])
            ids.extend(got["ids"])
            vectors.extend(got["embeddings"])
        self._ids = ids
        self._matrix = np.asarray(vectors, dtype=np.float32)

    def search(self, vector, k=10):
        """Return [(chunk id, cosine similarity)], best first. Vectors are unit length."""
        if self.search_mode == "exact":
            if self._matrix is None:
                self._load_matrix()
            if not self._ids:
                return []
            scores = self._matrix @ np.asarray(vector, dtype=np.float32)
            k = min(k, len(scores))
            top = np.argpartition(-scores, k - 1)[:k]
            top = sorted(top, key=lambda i: (-scores[i], self._ids[i]))
            return [(self._ids[i], float(scores[i])) for i in top]
        if self.count() == 0:
            return []
        result = self.collection.query(query_embeddings=[vector], n_results=min(k, self.count()),
                                       include=["distances"])
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]
