#!/usr/bin/env bash
# Build the image with Cloud Build and deploy it to Cloud Run.
#
#   PROJECT_ID=my-project REGION=europe-west1 ./deploy/cloudrun.sh
#
# The Gemini key is read from Secret Manager (secret "gemini-api-key"). Create it once with:
#   printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
set -euo pipefail

PROJECT_ID=${PROJECT_ID:?set PROJECT_ID}
REGION=${REGION:-europe-west1}
SERVICE=${SERVICE:-rag-knowledge-assistant}
REPO=${REPO:-containers}
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:$(git rev-parse --short HEAD)"

gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" --project "$PROJECT_ID"

gcloud builds submit --project "$PROJECT_ID" --tag "$IMAGE" --machine-type e2-highcpu-8 --timeout 1800s .

# The index lives in the image, so each instance is self-contained. One instance
# handles many concurrent requests: search is CPU-bound and fast, and /ask spends
# most of its time waiting on Gemini.
gcloud run deploy "$SERVICE" \
  --project "$PROJECT_ID" --region "$REGION" --image "$IMAGE" \
  --cpu 2 --memory 2Gi --concurrency 80 --min-instances 1 --max-instances 5 \
  --set-env-vars WORKERS=2,EMBED_THREADS=1,GEMINI_MODEL=gemini-3.5-flash-lite \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest \
  --allow-unauthenticated

gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)'
