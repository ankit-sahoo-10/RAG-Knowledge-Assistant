"""Chunk vectors in ChromaDB (cosine distance)."""

import chromadb

COLLECTION = "kb_chunks"


class VectorStore:
    def __init__(self, path=None, client=None):
        if client is None:
            settings = chromadb.Settings(anonymized_telemetry=False)
            client = (chromadb.PersistentClient(path=path, settings=settings) if path
                      else chromadb.EphemeralClient(settings=settings))
        self.client = client
        self.collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def reset(self):
        self.client.delete_collection(COLLECTION)
        self.collection = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def add(self, chunks, vectors, batch=1000):
        for start in range(0, len(chunks), batch):
            part = chunks[start:start + batch]
            self.collection.add(
                ids=[c.id for c in part],
                embeddings=vectors[start:start + batch],
                documents=[c.text for c in part],
                metadatas=[{"doc_id": c.doc_id, "title": c.title, "section": c.section} for c in part],
            )

    def count(self):
        return self.collection.count()

    def search(self, vector, k=10):
        """Return [(chunk id, cosine similarity)], best first."""
        if self.count() == 0:
            return []
        result = self.collection.query(query_embeddings=[vector], n_results=min(k, self.count()),
                                       include=["distances"])
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]
