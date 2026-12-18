import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.ingestion.pipeline import ingest_file
from app.routers.student import router as student_router
from app.retrieval.rag_chain import ask_stream
from app.sessions.session_store import (
    append_message,
    create_session as _create_session,
    delete_session as _delete_session,
    get_session as _get_session,
    list_sessions as _list_sessions,
    rename_session as _rename_session,
)
from app.vectorstore.chroma_store import delete_collection as _delete_collection, list_collections

load_dotenv()

_UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
os.makedirs(_UPLOAD_DIR, exist_ok=True)

# Offload sync ingest/chat work so the FastAPI event loop stays free.
_worker_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-worker")

app = FastAPI(title="COM BOT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(student_router)


class ChatRequest(BaseModel):
    question: str
    # Empty/omitted means "search every uploaded document" — see chat().
    collection_names: list[str] = []
    search_web: bool = False
    session_id: str | None = None


class CreateSessionRequest(BaseModel):
    name: str | None = None


class RenameSessionRequest(BaseModel):
    name: str


@app.post("/upload")
async def upload(file: UploadFile):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".pdf", ".pptx"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Only PDF and PPTX allowed.",
        )

    saved_path = os.path.join(_UPLOAD_DIR, file.filename)
    content = await file.read()
    with open(saved_path, "wb") as f:
        f.write(content)

    # Run synchronous ingestion off the event loop.
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_worker_executor, ingest_file, saved_path)


@app.get("/collections")
def get_collections():
    return {"collections": list_collections()}


@app.post("/chat")
async def chat(body: ChatRequest):
    available = list_collections()
    if not available:
        raise HTTPException(
            status_code=400,
            detail="No documents have been uploaded yet. Upload a PDF or PPTX first.",
        )

    # Empty/omitted collection_names means "search every uploaded document".
    collection_names = body.collection_names or available

    missing = [c for c in collection_names if c not in available]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"Collections not found: {missing}. Please upload the documents first.",
        )

    loop = asyncio.get_event_loop()
    q: asyncio.Queue = asyncio.Queue()

    # Run the synchronous chat generator (Gemini HTTP calls) on a background
    # thread and forward events to the async queue so the event loop stays free.
    def _worker():
        try:
            for event in ask_stream(
                body.question,
                collection_names,
                search_web=body.search_web,
            ):
                asyncio.run_coroutine_threadsafe(q.put(event), loop)
        except Exception as exc:
            logging.exception("ask_stream failed")
            asyncio.run_coroutine_threadsafe(
                q.put({"type": "error", "content": str(exc)}), loop
            )
        finally:
            asyncio.run_coroutine_threadsafe(q.put(None), loop)

    _worker_executor.submit(_worker)

    async def event_generator():
        full_answer = ""
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.get("type") == "token":
                    full_answer += item.get("content", "")
                elif item.get("type") == "clear":
                    full_answer = ""
                elif item.get("type") == "done":
                    links = [
                        f"- [{s.get('title') or s['href']}]({s['href']})"
                        for s in (item.get("web_sources") or [])
                        if s.get("href")
                    ]
                    if links:
                        # Saved with the answer so links survive a session reload.
                        full_answer += "\n\n**Web sources:**\n" + "\n".join(links)
                yield {"data": json.dumps(item)}
        finally:
            if body.session_id and full_answer:
                append_message(body.session_id, "user", body.question)
                append_message(body.session_id, "assistant", full_answer)

    return EventSourceResponse(event_generator())


@app.delete("/collection/{collection_name}")
def delete_collection(collection_name: str):
    if collection_name not in list_collections():
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_name}' not found.",
        )
    _delete_collection(collection_name)
    return {"status": "deleted", "collection_name": collection_name}


# ── Session endpoints ──────────────────────────────────────────────────────────

@app.get("/sessions")
def get_sessions():
    return {"sessions": _list_sessions()}


@app.post("/sessions")
def create_session(body: CreateSessionRequest):
    return _create_session(body.name)


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    session = _get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.patch("/sessions/{session_id}")
def rename_session(session_id: str, body: RenameSessionRequest):
    if not _rename_session(session_id, body.name):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "renamed"}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    if not _delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "deleted"}
