#!/bin/sh
set -e

# FastAPI backend runs on a fixed internal port; Gradio (the container's
# public-facing process) talks to it over 127.0.0.1 (not localhost — on some
# images localhost resolves to ::1 and the connection is refused).
export BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

cleanup() {
    echo "Shutting down..."
    kill "$UVICORN_PID" 2>/dev/null || true
    kill "$GRADIO_PID" 2>/dev/null || true
    exit 0
}
trap cleanup TERM INT

uvicorn main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

# Wait for the backend to be ready before starting the UI. Cold starts can
# be slow (loading chromadb and the embedding model).
for i in $(seq 1 150); do
    if curl -sf http://127.0.0.1:8000/collections > /dev/null 2>&1; then
        break
    fi
    sleep 1
done

# Receives Cloud Run's health checks on $PORT. Not exec'd so this script
# stays PID 1 and can stop both processes on SIGTERM.
uvicorn ui.combined_app:app --host 0.0.0.0 --port "${PORT:-7860}" &
GRADIO_PID=$!

wait "$GRADIO_PID"
cleanup
