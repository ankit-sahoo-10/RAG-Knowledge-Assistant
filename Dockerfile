FROM python:3.13-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    HOME=/srv \
    CORPUS_DIR=/srv/data/corpus \
    INDEX_DIR=/srv/data/index

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# fetch the embedding model at build time so containers start without network access to it
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as M; M()(['warm up'])"

COPY app ./app
COPY data/generate_corpus.py ./data/

# build the corpus and the index into the image; Cloud Run instances then start ready
ARG DOC_COUNT=5000
RUN python data/generate_corpus.py --out data/corpus --count ${DOC_COUNT} \
    && python -m app.ingest

ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS:-1}"]
