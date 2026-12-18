"""Builds retrievable chunks from a PDF's extracted/classified content.

One chunk per table (never split across chunks), one per diagram
(paraphrase + raw labels together), one per chart (trend description + key
values, stringified). Plain-text pages are chunked normally. Decorative
images get no retrievable chunk (classify.py already logged them).

This is also where extract.py -> classify.py -> extractors/* get wired
together into the final list[Document] that pdf_loader.py returns, since
pdf_loader.py is scoped to PDF parsing only and pipeline.py is scoped to
orchestration with no LLM calls — the classification/extraction calls that
require an LLM belong here instead.
"""
from __future__ import annotations

import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.classify import ClassificationResult, classify_images
from app.ingestion.extract import ExtractedImage, PageExtraction, extract_pdf
from app.ingestion.extractors.chart_extractor import extract_chart
from app.ingestion.extractors.diagram_extractor import extract_diagram
from app.ingestion.extractors.table_extractor import extract_table

# Plain-text pages only get split into paragraph-sized pieces once they
# exceed this length; short slides/pages stay as one chunk.
_TEXT_SPLIT_THRESHOLD = 1500
_text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

_IMAGE_EXPORT_DIR = os.getenv("EXTRACTED_IMAGE_DIR", "./data/extracted_images")


def _save_image(image: ExtractedImage, filename_stem: str) -> str:
    out_dir = os.path.join(_IMAGE_EXPORT_DIR, filename_stem)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{image.image_id}.png")
    with open(path, "wb") as f:
        f.write(image.crop_bytes)
    return path


def _make_chunk(
    content: str,
    content_type: str,
    source_page: int,
    filename: str,
    source_image_path: str | None = None,
    slide_title: str | None = None,
    validation_status: str = "not_checked",
) -> Document:
    metadata = {
        "content_type": content_type,
        "source_page": source_page,
        "source_image_path": source_image_path,
        "slide_title": slide_title,
        "validation_status": validation_status,
        # Kept for compatibility with existing retrieval code
        # (chroma_store.py, rag_chain._format_context).
        "source": filename,
        "file_type": "pdf",
        "page": source_page,
    }
    # Chroma rejects None metadata values outright, so drop rather than keep
    # them — callers reading metadata.get("source_image_path") still see the
    # same "null" semantics via a missing key.
    metadata = {k: v for k, v in metadata.items() if v is not None}
    return Document(page_content=content, metadata=metadata)


def _table_chunk(image: ExtractedImage, filename: str, image_path: str) -> Document | None:
    extraction = extract_table(image.crop_bytes)
    if not extraction.rows:
        return None

    content = extraction.raw_markdown.strip()
    if extraction.issues:
        content += "\n\n<!-- validation issues: " + "; ".join(extraction.issues) + " -->"

    return _make_chunk(
        content,
        "table",
        image.page_number,
        filename,
        image_path,
        validation_status="match" if extraction.valid else "flagged",
    )


def _diagram_chunk(image: ExtractedImage, filename: str, image_path: str) -> Document | None:
    extraction = extract_diagram(image.crop_bytes)
    if not extraction.paraphrase.strip():
        return None

    labels = ", ".join(extraction.raw_labels) if extraction.raw_labels else "(none detected)"
    content = f"{extraction.paraphrase.strip()}\n\nRaw labels: {labels}"

    return _make_chunk(
        content,
        "diagram",
        image.page_number,
        filename,
        image_path,
        validation_status="match" if extraction.raw_labels else "flagged",
    )


def _chart_chunk(image: ExtractedImage, filename: str, image_path: str) -> Document | None:
    extraction = extract_chart(image.crop_bytes)
    if not extraction.valid:
        return None

    key_values = ", ".join(f"{k}: {v}" for k, v in extraction.key_values.items()) or "(none)"
    series = ", ".join(extraction.series) or "(none)"
    content = (
        f"Chart type: {extraction.chart_type or 'unknown'}\n"
        f"X axis: {extraction.x_axis_label or 'n/a'}\n"
        f"Y axis: {extraction.y_axis_label or 'n/a'}\n"
        f"Series: {series}\n"
        f"Trend: {extraction.trend_description or 'n/a'}\n"
        f"Key values: {key_values}"
    )

    return _make_chunk(content, "chart", image.page_number, filename, image_path, validation_status="match")


_TYPE_EXTRACTORS = {
    "TABLE": _table_chunk,
    "DIAGRAM": _diagram_chunk,
    "CHART": _chart_chunk,
}


def _text_chunks(page: PageExtraction, filename: str) -> list[Document]:
    text = page.text.strip()
    if not text:
        return []

    if len(text) <= _TEXT_SPLIT_THRESHOLD:
        return [_make_chunk(text, "text", page.page_number, filename)]

    return [
        _make_chunk(part, "text", page.page_number, filename)
        for part in _text_splitter.split_text(text)
    ]


def build_chunks(
    pages: list[PageExtraction],
    classifications: dict[str, ClassificationResult],
    filename: str,
) -> list[Document]:
    filename_stem = os.path.splitext(filename)[0]
    chunks: list[Document] = []

    for page in pages:
        for image in page.images:
            result = classifications.get(image.image_id)
            if result is None or result.category == "DECORATIVE":
                continue  # decorative images: no retrievable chunk

            image_path = _save_image(image, filename_stem)
            chunk = _TYPE_EXTRACTORS[result.category](image, filename, image_path)
            if chunk is not None:
                chunks.append(chunk)

        chunks.extend(_text_chunks(page, filename))

    return chunks


def build_chunks_for_pdf(file_path: str, filename: str) -> list[Document]:
    """Full PDF -> chunks pipeline: extract, classify, type-specific extract, chunk."""
    pages = extract_pdf(file_path)
    classifications = classify_images(pages)
    return build_chunks(pages, classifications, filename)
