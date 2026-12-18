# COM BOT

Retrieval-augmented tutor for course PDFs and slide decks. Admins upload lectures. Students ask questions and take quizzes against those lectures.

The application code is in [`rag-doc-qa`](rag-doc-qa). Run every command below from that directory.

Two processes:

| Process | Command | Address |
| --- | --- | --- |
| API | `uvicorn main:app` | `http://127.0.0.1:8000` |
| UI | `uvicorn ui.combined_app:app` | `http://127.0.0.1:7860` |

The admin UI is at `/`. The student UI is at `/student/`. The UI calls the API over HTTP. Set `BASE_URL` to `http://127.0.0.1:8000`. Use `127.0.0.1`, because `localhost` can resolve to IPv6 and the connection is refused.

Longer guides, in the same folder as this file:

- [COM-BOT-how-to-run.pdf](COM-BOT-how-to-run.pdf) — install, environment, Docker, and Cloud Run
- [COM-BOT-workflows.pdf](COM-BOT-workflows.pdf) — each workflow, stage by stage
- [COM-BOT-system-architecture.pdf](COM-BOT-system-architecture.pdf) — visual system architecture with diagrams (topology, ingestion, RAG flow, Gemini chat and vision, data model, Cloud Run)
- [COM-BOT-operations-runbook.pdf](COM-BOT-operations-runbook.pdf) — production operations, Cloud Run limits, backup/recovery, and troubleshooting
- [COM-BOT-architecture-and-testing.pdf](COM-BOT-architecture-and-testing.pdf) — architecture constraints, intentional quirks, and manual smoke-test checklist
- [COM-BOT-admin-user-guide.pdf](COM-BOT-admin-user-guide.pdf) — 1-page non-technical admin guide for managing lectures, students, and analytics
- [COM-BOT-ai-developer-guide.pdf](COM-BOT-ai-developer-guide.pdf) — how to continue building with AI assistants (context map, prompt templates, and codebase traps)

## Install

The container image uses Python 3.13. Use that version locally.

```bash
cd rag-doc-qa
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first upload or chat downloads the embedding model `BAAI/bge-small-en-v1.5` from Hugging Face unless it is already cached.

## Configure

```bash
cp .env.example .env
```

`GEMINI_API_KEY` is required. Chat, moderation, and quizzes use Gemini (`GEMINI_CHAT_MODEL`, default `gemini-3.5-flash`). PDF image classification and table, diagram, and chart extraction use Gemini vision (`GEMINI_VISION_MODEL`, default `gemini-4-hydrogen`). A text-only PDF can still be stored if a vision call is not needed. Set `LLM_BACKEND=gemini`.

Leave `ADMIN_PASSWORD` blank for local development. The admin UI is then open. Set it before deploying. `deploy.sh` exits when it is empty.

Storage paths in the example file are relative to `rag-doc-qa`:

- `./chroma_db` — vectors
- `./data/uploads` — original files
- `./data/sessions` — admin chats
- `./data/app.db` — student accounts, usage, chats, and quizzes

A fresh clone has none of this data. Those paths are gitignored.

## Run locally

`start.sh` starts the API, waits until `GET /collections` answers, then starts the UI. `curl` must be on `PATH`.

```bash
cd rag-doc-qa
source .venv/bin/activate
./start.sh
```

Stop with Ctrl-C.

To keep the logs separate, start the API first:

```bash
# terminal 1
uvicorn main:app --host 127.0.0.1 --port 8000

# terminal 2
export BASE_URL=http://127.0.0.1:8000
uvicorn ui.combined_app:app --host 0.0.0.0 --port 7860
```

Open [http://127.0.0.1:7860/](http://127.0.0.1:7860/) for the admin UI and [http://127.0.0.1:7860/student/](http://127.0.0.1:7860/student/) for the student UI.

```bash
curl -s http://127.0.0.1:8000/collections
```

An empty database returns `"collections": []`. Upload a PDF or PPTX from the admin UI before chatting. The first image-heavy PDF can take a long time. The upload client waits up to 50 minutes.

## Docker

Build from `rag-doc-qa`. `.dockerignore` excludes `.env`, so pass it at run time. Data inside the container is removed with the container unless you mount the storage paths.

```bash
docker build -t rag-doc-qa .
docker run --rm -p 7860:7860 --env-file .env rag-doc-qa
```

## Cloud Run

From `rag-doc-qa`, after `gcloud auth login --update-adc` and with `ADMIN_PASSWORD` set in `.env`:

```bash
./deploy.sh
```

The script deploys service `rag-doc-qa` in `us-central1` on project `medgemma-503314`. Lectures, uploads, sessions, and the student database stay on the machine or container disk (`./chroma_db` and `./data`). They are not copied to Cloud Storage. A new Cloud Run instance starts empty.
