"""TABLE-classified image -> markdown table via one vision call, with
post-parse validation that every row's column count matches the header
before it's trusted.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.ingestion.vision_client import ask_vision

_TABLE_PROMPT = """This image contains a table. Extract it as a markdown table.
Infer appropriate column headers from what's visually present in the table
(e.g. for a drug-class table: Class | Agents | Mechanism | Strengths | Adverse Effects).

Rules:
- One row per distinct category/class shown in the source
- If a cell contains multiple items (e.g. multiple drug names), keep them in one cell separated by commas
- Do not add rows, columns, or data not visibly present in the image
- Preserve exact terminology and spelling from the source
- If a column value is missing/blank in the source, leave the cell empty — do not infer or guess
Return ONLY the markdown table, no commentary before or after."""

_SEPARATOR_ROW = re.compile(r"^\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*$")


class TableExtraction(BaseModel):
    raw_markdown: str
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    valid: bool = False
    issues: list[str] = Field(default_factory=list)


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_markdown_table(markdown: str) -> TableExtraction:
    lines = [ln for ln in markdown.strip().splitlines() if ln.strip()]
    if not lines:
        return TableExtraction(raw_markdown=markdown, issues=["empty response"])

    headers = _split_row(lines[0])
    col_count = len(headers)

    data_lines = lines[1:]
    if data_lines and _SEPARATOR_ROW.match(data_lines[0].strip().strip("|")):
        data_lines = data_lines[1:]

    rows: list[list[str]] = []
    issues: list[str] = []
    for i, line in enumerate(data_lines, start=2):
        cells = _split_row(line)
        if len(cells) != col_count:
            issues.append(f"row {i} has {len(cells)} cells, expected {col_count}: {line!r}")
            continue
        rows.append(cells)

    return TableExtraction(
        raw_markdown=markdown,
        headers=headers,
        rows=rows,
        valid=bool(rows) and not issues,
        issues=issues,
    )


def extract_table(image_bytes: bytes) -> TableExtraction:
    raw = ask_vision(_TABLE_PROMPT, image_bytes)
    return _parse_markdown_table(raw)
