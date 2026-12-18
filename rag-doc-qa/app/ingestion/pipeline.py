import os
import re

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.pptx_loader import load_pptx
from app.vectorstore.chroma_store import (
    collection_has_documents,
    get_or_create_collection,
    invalidate_bm25_cache,
)

load_dotenv()

_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def ingest_file(file_path: str) -> dict:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        docs = load_pdf(file_path)
        file_type = "pdf"
    elif ext == ".pptx":
        docs = load_pptx(file_path)
        file_type = "pptx"
    else:
        raise ValueError(f"Unsupported file type: '{ext}'")

    basename = os.path.splitext(os.path.basename(file_path))[0].lower()
    # ChromaDB requires names that start and end with a letter/digit, so a
    # filename like "notes (1).pdf" (-> "notes_1_") must not keep the "_" edges.
    collection_name = re.sub(r"[^a-z0-9]+", "_", basename)[:63].strip("_")
    if len(collection_name) < 3:
        collection_name = f"doc_{collection_name}".strip("_")

    if collection_has_documents(collection_name):
        return {
            "status": "already_ingested",
            "collection_name": collection_name,
            "chunk_count": 0,
        }

    vectorstore = get_or_create_collection(collection_name)

    # PDFs arrive already chunked per-table/diagram/chart/page by
    # app/ingestion/chunk.py — re-splitting here would break the "never
    # split a table across chunks" rule, so only pptx goes through the
    # generic splitter.
    chunks = docs if file_type == "pdf" else _splitter.split_documents(docs)
    vectorstore.add_documents(chunks)
    # Hybrid retrieval's BM25 index is built from Chroma's stored chunks —
    # drop any stale cache so it's rebuilt to include this collection's data.
    invalidate_bm25_cache(collection_name)

    return {
        "status": "success",
        "collection_name": collection_name,
        "chunk_count": len(chunks),
        "file_type": file_type,
    }
