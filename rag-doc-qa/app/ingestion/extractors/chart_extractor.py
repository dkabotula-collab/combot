"""CHART-classified image -> structured JSON (chart type, axes, series,
trend, key values). Retries once, as a follow-up on the same conversation,
if the first response doesn't parse as JSON.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from app.ingestion.vision_client import ask_vision, ask_vision_followup

_CHART_PROMPT = """This image is a chart, graph, or curve. Extract as JSON with this schema:
{
  "chart_type": "string, e.g. line/bar/pharmacokinetic curve",
  "x_axis_label": "string or null",
  "y_axis_label": "string or null",
  "series": ["names of each curve/series if multiple, else empty list"],
  "trend_description": "1-2 sentence description of the shape/trend",
  "key_values": {"any labeled points, peaks, or thresholds visible, as key: value pairs"}
}
Only include values you can actually read from the image. Use null/empty rather than guessing.
Return ONLY valid JSON, no commentary."""

_RETRY_PROMPT = "Your previous output was not valid JSON. Return only the JSON object."

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class ChartExtraction(BaseModel):
    chart_type: str | None = None
    x_axis_label: str | None = None
    y_axis_label: str | None = None
    series: list[str] = Field(default_factory=list)
    trend_description: str | None = None
    key_values: dict = Field(default_factory=dict)
    valid: bool = True
    raw_response: str = ""


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text.strip()).strip()


def _try_parse(raw: str) -> dict | None:
    try:
        parsed = json.loads(_strip_fences(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_chart(image_bytes: bytes) -> ChartExtraction:
    first_response = ask_vision(_CHART_PROMPT, image_bytes)
    parsed = _try_parse(first_response)
    raw_response = first_response

    if parsed is None:
        raw_response = ask_vision_followup(
            _CHART_PROMPT, image_bytes, first_response, _RETRY_PROMPT
        )
        parsed = _try_parse(raw_response)

    if parsed is None:
        return ChartExtraction(valid=False, raw_response=raw_response)

    return ChartExtraction(
        chart_type=parsed.get("chart_type"),
        x_axis_label=parsed.get("x_axis_label"),
        y_axis_label=parsed.get("y_axis_label"),
        series=parsed.get("series") or [],
        trend_description=parsed.get("trend_description"),
        key_values=parsed.get("key_values") or {},
        valid=True,
        raw_response=raw_response,
    )
