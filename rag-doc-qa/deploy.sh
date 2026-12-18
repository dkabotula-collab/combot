#!/bin/bash
# One-time setup + deploy script for hosting rag-doc-qa on Cloud Run.
# Run this after `gcloud auth login --update-adc` has completed successfully.
set -euo pipefail

PROJECT_ID="medgemma-503314"
REGION="us-central1"
SERVICE_NAME="rag-doc-qa"

# Pull deploy settings from .env (Gemini key, admin password, token limits).
set -a
# shellcheck disable=SC1091
source .env
set +a

gcloud config set project "$PROJECT_ID"

echo "== Enabling required APIs =="
gcloud services enable \
    run.googleapis.com \
    artifactregistry.googleapis.com \
    cloudbuild.googleapis.com

ENV_VARS="LLM_BACKEND=gemini"
ENV_VARS="${ENV_VARS},BASE_URL=http://127.0.0.1:8000"
if [ -z "${ADMIN_PASSWORD:-}" ]; then
    echo "ERROR: ADMIN_PASSWORD is not set in .env — refusing to deploy an unprotected admin UI." >&2
    exit 1
fi
ENV_VARS="${ENV_VARS},ADMIN_USERNAME=${ADMIN_USERNAME:-admin}"
ENV_VARS="${ENV_VARS},ADMIN_PASSWORD=${ADMIN_PASSWORD}"
if [ -n "${MASTER_PASSWORD:-}" ]; then
    ENV_VARS="${ENV_VARS},MASTER_PASSWORD=${MASTER_PASSWORD}"
fi
if [ -n "${GEMINI_API_KEY:-}" ]; then
    ENV_VARS="${ENV_VARS},GEMINI_API_KEY=${GEMINI_API_KEY}"
fi
if [ -n "${GEMINI_CHAT_MODEL:-}" ]; then
    ENV_VARS="${ENV_VARS},GEMINI_CHAT_MODEL=${GEMINI_CHAT_MODEL}"
fi
if [ -n "${GEMINI_VISION_MODEL:-}" ]; then
    ENV_VARS="${ENV_VARS},GEMINI_VISION_MODEL=${GEMINI_VISION_MODEL}"
fi

echo "== Building and deploying to Cloud Run =="
gcloud run deploy "$SERVICE_NAME" \
    --source . \
    --region "$REGION" \
    --allow-unauthenticated \
    --max-instances 1 \
    --min-instances 0 \
    --memory 4Gi \
    --cpu 2 \
    --timeout 3600 \
    --set-env-vars "$ENV_VARS"

echo "== Done. Service URL: =="
gcloud run services describe "$SERVICE_NAME" --region "$REGION" --format="value(status.url)"
