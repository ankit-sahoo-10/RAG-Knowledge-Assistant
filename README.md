# RAG Knowledge Assistant

Question answering over a company knowledge base of 5,000 internal documents.
Questions go through hybrid retrieval (BM25 + embeddings in ChromaDB), a
re-ranker, and Gemini, which answers only from the retrieved sources and cites
them. A grounding check verifies every sentence against the sources it cites
and turns unsupported answers into a refusal. Runs as a FastAPI service in
Docker and deploys to Cloud Run.

```
          POST /ask {"question": "How long can new parents take off in our Portugal office?"}
                                   │
                    ┌──────────────┴───────────────┐
            ┌───────▼────────┐             ┌───────▼────────┐
            │ BM25 (top 30)  │             │ MiniLM vector  │
            │ keyword index  │             │ search (top 30)│  ChromaDB
            └───────┬────────┘             └───────┬────────┘
                    └──────────┬───────────────────┘
                     score fusion (min-max, α = 0.5)
                               │
                     coverage re-ranker (top 20 → 5)
                               │
                  Gemini: answer from numbered sources,
                  JSON output with [n] citations
                               │
                  grounding check: every sentence cited;
                  numbers, IDs and names found in the
                  cited source, otherwise refuse
                               │
          {"answer": "... 24 weeks of fully paid leave [1].", "citations": [1], "sources": [...]}
```

## Knowledge base

The corpus is synthetic, for a fictional company called Halden Systems, so the
evaluation has known answers. `data/generate_corpus.py` writes 5,000
documents deterministically (seed 7):

| Type | Docs | Facts in each |
|------|-----:|---------------|
| Service runbooks | 600 | owning team, on-call channel, port, datastore, p99 SLO, region, deploy window |
| Incident postmortems | 3,380 | service, date, duration, root cause, customer impact, follow-up |
| Feature pages | 270 | plans, usage limit, feature flag, launch quarter, team |
| Office policies | 150 | one of 8 policies (parental leave, remote work, ...) for one of 20 offices |
| Architecture decisions | 600 | chosen vs rejected technology, component, reason |

Documents are split into 5,600 chunks of up to 120 words. Short sections are
packed together and each chunk carries its document title and section name.

## Retrieval

- **BM25** (`app/bm25.py`): its own Okapi BM25 implementation. Hyphenated names like
  `ledger-sync` are indexed whole and as parts.
- **Dense** (`app/embeddings.py`, `app/vector_store.py`): all-MiniLM-L6-v2 through
  ONNX on CPU, with vectors stored in ChromaDB. Gemini embeddings are also supported
  (`EMBEDDER=gemini`), but the free tier allows 1,000 texts per day, which is too few
  for 5,600 chunks.
- **Fusion** (`app/retrieval.py`): a weighted sum of min-max normalized BM25 and
  cosine scores. Reciprocal rank fusion is available for comparison.
- **Re-ranking** (`app/rerank.py`): rescores the top 20 by how much of the
  question's IDF-weighted terms each chunk and its title contain. An optional Gemini
  re-ranker costs one extra call per question.

## Evaluation

### Retrieval

`eval/questions.jsonl` holds 150 test questions with known source documents. About
half leave out the identifier and describe the thing instead: "the outage where the
connection pool ran out" instead of an incident number, and "Portugal" instead of
the Lisbon office. The fusion weight was chosen on a separate set of 146 dev
questions (`eval/dev_questions.jsonl`), not on the test set.

`python -m eval.retrieval_eval` on the test set:

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | ms/query |
|---------------|---------:|---------:|----------:|----:|---------:|
| BM25 | 0.927 | 0.933 | 0.953 | 0.932 | 2 |
| Dense (MiniLM) | 0.600 | 0.727 | 0.760 | 0.649 | 6 |
| Hybrid, rank fusion | 0.727 | 0.907 | 0.967 | 0.801 | 10 |
| Hybrid, score fusion | 0.820 | 0.960 | 0.993 | 0.885 | 10 |
| **Hybrid, score fusion + re-rank** | **0.900** | **0.960** | **0.993** | **0.926** | 13 |

On the dev set the same configuration scores 0.904 / 0.966 / 0.986 (recall@1/5/10).

What the numbers show:

- BM25 is very strong whenever a question names the thing: a service name or an
  incident number matches exactly. It fails on paraphrase. It finds 50% of the office
  policy questions at top 5, because "Portugal" never appears in the Lisbon
  document.
- MiniLM handles those paraphrases (95% on policies), but it is weak on
  identifiers. It ranks "ADR-0363" near every other ADR.
- Rank fusion threw away how confident each retriever was, and scored below BM25
  on recall@1. Score fusion keeps it, and the re-ranker fixes most of the remaining
  top-1 mistakes.

### Answers

`python -m eval.answer_eval --n 40 --delay 4.5` runs the full pipeline with Gemini.
Model `gemini-3.1-flash-lite`, 40 answerable test questions plus 6 the knowledge
base cannot answer:

| Metric | Result |
|--------|-------:|
| Correct answers | 39 / 40 (97.5%) |
| Answer cites the right source document | 39 / 40 |
| Declined the 6 unanswerable questions | 6 / 6 |
| Wrong answers shown to the user | 1 |
| Median end-to-end latency | 2.7 s |

The one wrong answer: for "Where should I page someone if media-scheduler is
broken?", retrieval returned the service's postmortems instead of its runbook. The
model then quoted a true but irrelevant line from a postmortem ("use #ask-platform
before paging anyone"). The line is supported by its source, so the grounding check
lets it through. Grounding checks support, not relevance.

Latency was measured on the free tier while Gemini was returning "high demand"
errors. Half the calls finished in under 2.7 s, but retries pushed a few past 30 s,
so the tail here reflects the free tier, not the service. Retrieval itself takes
about 13 ms.

An earlier run surfaced two bugs, both now fixed. The model sometimes put
citations only in the JSON list, not inline, and the grounding check refused those
correct answers. The scorer also failed to strip trailing full stops.

An answer counts as correct when every number and identifier in the expected
answer appears in it, along with at least 75% of its other words.

### Load

`python scripts/loadtest.py --concurrency 50 --requests 3000` against the Docker
image, limited to 2 CPUs (`--cpus 2`), with 2 workers, on `/search`:

| Concurrency | Requests | Errors | Throughput | p50 | p95 | p99 |
|------------:|---------:|-------:|-----------:|----:|----:|----:|
| 50 | 3,000 | 0 | 215 req/s | 169 ms | 645 ms | 964 ms |

Two fixes made the biggest difference here:

- The embedding library pads every input to 256 tokens. Queries now skip the
  padding, which gives the same vector at 5 ms instead of 60 ms.
- onnxruntime and numpy start one thread per host core, which is far more than
  the container's 2 CPUs. Both are now capped.

Together these took throughput from 41 to 215 req/s. `/ask` spends most of its
time waiting on Gemini; the eval above shows its latency.

## Run

```bash
docker compose up -d --build     # builds the corpus and index into the image (~5 min)
curl localhost:8080/health
curl -s localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question": "Which port does ledger-router listen on?"}'
```

Put `GEMINI_API_KEY` in `.env` (see `.env.example`). Without it, `/search` still
works and `/ask` returns 503.

Locally, without Docker:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python data/generate_corpus.py
.venv/bin/python -m app.ingest
.venv/bin/uvicorn app.main:app --port 8080
.venv/bin/pytest
```

## API

| Method | Path | Body | Returns |
|--------|------|------|---------|
| POST | `/ask` | `{"question", "k"?}` | answer, `answerable`, citations, sources, grounding report, timings |
| POST | `/search` | `{"query", "k"?, "mode"?: bm25\|dense\|hybrid}` | ranked chunks with scores |
| GET | `/health` | | index size, whether an LLM key is set |
| GET | `/metrics` | | request count, errors, p50/p95 latency per route |

## Deploy to Cloud Run

```bash
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
PROJECT_ID=my-project REGION=europe-west1 ./deploy/cloudrun.sh
```

The script builds the image with Cloud Build, pushes it to Artifact Registry, and
deploys with 2 vCPU, 2 GiB, a concurrency of 80 and at least one warm instance. The
key comes from Secret Manager. The index is baked into the image, so each instance is
self-contained.

## Configuration

| Variable | Default | |
|----------|---------|-|
| `GEMINI_API_KEY` | | needed for `/ask` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | answer model |
| `EMBEDDER` | `local` | `local`, `gemini` or `hash` (tests) |
| `FUSION` / `FUSION_ALPHA` | `score` / `0.5` | fusion method and BM25 weight |
| `RERANK` | `coverage` | `coverage`, `gemini` or `none` |
| `DENSE_SEARCH` | `exact` | `exact` or `hnsw` (Chroma's HNSW missed true neighbours at default settings on this corpus) |
| `TOP_K` | `5` | sources passed to the model |
| `WORKERS` | `1` | uvicorn workers |

## Layout

```
app/        chunking, BM25, embeddings, Chroma store, retrieval, re-ranking,
            answering, grounding, pipeline, FastAPI app, metrics
data/       corpus generator
eval/       question sets, retrieval and answer evaluations
scripts/    load test
deploy/     Cloud Run script
tests/      pytest suite (no network needed)
```
