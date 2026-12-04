"""Build the search index from the corpus.

    python -m app.ingest            # uses settings from the environment
"""

import argparse
import sys
import time

from app.config import settings
from app.documents import chunk_corpus, load_corpus
import os

from app.embeddings import CachedEmbedder, make_embedder
from app.knowledge_base import KnowledgeBase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=settings.corpus_dir)
    parser.add_argument("--index", default=settings.index_dir)
    args = parser.parse_args()

    start = time.time()
    docs = load_corpus(args.corpus)
    if not docs:
        sys.exit(f"no documents in {args.corpus}; run data/generate_corpus.py first")
    chunks = chunk_corpus(docs, settings.chunk_size, settings.chunk_overlap)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")

    def progress(done, total):
        print(f"\rembedded {done}/{total}", end="", flush=True)

    os.makedirs(args.index, exist_ok=True)
    cache_key = (f"gemini:{settings.embed_model}:{settings.embed_dim}" if settings.embedder == "gemini"
                 else settings.embedder)
    cache_path = os.path.join(args.index, "embeddings.jsonl")
    embedder = CachedEmbedder(make_embedder(settings, indexing=True), cache_path, cache_key)
    KnowledgeBase(args.index).build(chunks, embedder, progress=progress)
    print(f"\nindex written to {args.index} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
