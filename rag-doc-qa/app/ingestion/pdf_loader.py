import os

from langchain_core.documents import Document

from app.ingestion.chunk import build_chunks_for_pdf


def load_pdf(file_path: str) -> list[Document]:
    filename = os.path.basename(file_path)
    try:
        return build_chunks_for_pdf(file_path, filename)
    except Exception as e:
        raise ValueError(f"Could not load PDF {filename}: {str(e)}")
