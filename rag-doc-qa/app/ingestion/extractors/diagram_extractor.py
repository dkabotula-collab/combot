"""DIAGRAM-classified image -> paraphrased description (2-4 sentences) plus
raw text labels, captured separately: raw labels help exact-match retrieval,
the paraphrase helps semantic retrieval.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.ingestion.vision_client import ask_vision

_PARAPHRASE_PROMPT = """This image is a conceptual/mechanism diagram. Write a paraphrased description
(NOT a transcription of the text labels) in 2-4 sentences covering:
1. What entities/sites/components are shown
2. What acts on or relates to what, and how
3. The overall relationship or pathway the diagram is illustrating
Write it as prose a subject-matter expert could understand without seeing the image.
Do not simply list the labels in the image."""

# Kept as a separate, deliberately narrow follow-up call rather than folding
# into the paraphrase prompt above, so the verbatim paraphrase prompt's
# "do not simply list the labels" instruction stays uncontaminated by a
# request for exactly that.
_LABELS_PROMPT = """List every distinct text label visible in this image, exactly as written,
one per line. Do not add commentary, numbering, or labels that aren't visibly present."""


class DiagramExtraction(BaseModel):
    paraphrase: str
    raw_labels: list[str] = Field(default_factory=list)


def extract_diagram(image_bytes: bytes) -> DiagramExtraction:
    paraphrase = ask_vision(_PARAPHRASE_PROMPT, image_bytes)
    labels_raw = ask_vision(_LABELS_PROMPT, image_bytes)
    labels = [line.strip("-•* \t") for line in labels_raw.splitlines() if line.strip()]
    return DiagramExtraction(paraphrase=paraphrase, raw_labels=labels)
