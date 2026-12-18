You are building COM BOT, a RAG application using LangChain, FastAPI, ChromaDB, SQLite, and Gradio.

Stack constraints (never deviate):
- LangChain LCEL pipe syntax only (no ConversationalRetrievalChain, no legacy chains)
- ChromaDB persisted to CHROMA_DB_PATH (default ./chroma_db, never in-memory)
- Local text embeddings via FastEmbedEmbeddings (model: BAAI/bge-small-en-v1.5)
- Chat/moderation/MCQ models created via app/llm_backend.py (LLM_BACKEND=gemini; Gemini chat default: gemini-3.5-flash)
- PDF image classification and table/diagram/chart extraction via Gemini vision in app/ingestion/vision_client.py (default: gemini-4-hydrogen)
- Custom python-pptx loader only (never LangChain's UnstructuredPowerPointLoader)
- FastAPI with SSE streaming on /chat and /user/chat endpoints
- SQLite (rollback journal, never WAL) for student accounts, sessions, quiz history, and usage at APP_DB_PATH (default ./data/app.db)
- Lectures, uploads, sessions, and SQLite stay on local disk. No Cloud Storage sync, no GCS_BUCKET, and no restore/upload loop
- All env vars loaded via python-dotenv from .env

File responsibilities (strict):
- app/ingestion/pdf_loader.py → PDF loader entrypoint, returns list[Document]
- app/ingestion/extract.py → PyMuPDF page/image extraction + recurring-logo phash dedup, no LLM calls
- app/ingestion/classify.py → heuristic + Gemini vision image classification
- app/ingestion/extractors/* → type-specific TABLE/DIAGRAM/CHART vision extractors
- app/ingestion/chunk.py → wires extract → classify → extractors into list[Document] chunks
- app/ingestion/pptx_loader.py → PPTX parsing only, returns list[Document]
- app/ingestion/pipeline.py → orchestrates loaders + PPTX chunking + Chroma storage, no LLM calls
- app/vectorstore/chroma_store.py → all ChromaDB + BM25 hybrid retrieval operations, no parsing logic
- app/llm_backend.py → Gemini chat model factory
- app/retrieval/moderator.py → safety classification chain only
- app/retrieval/rag_chain.py → RAG + web-fallback streaming chain only, no file I/O
- app/retrieval/mcq_chain.py → grounded NBME-style MCQ generation only, no file I/O
- app/sessions/session_store.py → file-backed JSON admin chat sessions
- app/auth/* → SQLite connection/schema, student accounts/tokens/usage, student chat sessions, quiz history
- app/routers/student.py → student auth, /user/* routes, and /admin/* account/analytics routes
- main.py → FastAPI app init, admin upload/collection/chat/session routes, and student router registration
- ui/gradio_app.py → admin UI only, calls FastAPI via HTTP, no LangChain imports
- ui/student_app.py → student UI only, calls FastAPI via HTTP, no LangChain imports
- ui/combined_app.py → mounts student UI at /student and admin UI at /

When editing a file, only touch that file unless explicitly told otherwise.
When I say "only fix X", do not refactor anything else.
