"""Two-pass image classification: cheap heuristics first (no LLM call), then
one Gemini vision call per image that isn't confidently DECORATIVE. Every
decision — heuristic or vision — is logged to classification_log.jsonl for
audit, which matters for a clinical-adjacent deck.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from app.ingestion.extract import ExtractedImage, PageExtraction
from app.ingestion.vision_client import ask_vision

Category = Literal["TABLE", "DIAGRAM", "CHART", "DECORATIVE"]
_VALID_CATEGORIES = {"TABLE", "DIAGRAM", "CHART", "DECORATIVE"}

_CLASSIFICATION_PROMPT = """Classify this image into exactly one category: TABLE, DIAGRAM, CHART, or DECORATIVE.
- TABLE: structured rows/columns of data (drug classes, comparison grids, dosing tables)
- DIAGRAM: relationships, flowcharts, anatomical/mechanism diagrams, pathway illustrations
- CHART: graphs, plots, or curves with labeled axes
- DECORATIVE: stock photography, logos, purely illustrative images with no data content
Respond with only the single category word, nothing else."""

# Heuristic thresholds for pre-marking obvious branding/decoration without a
# vision call: image area relative to page area, aspect ratio, and position.
_SMALL_AREA_FRAC = 0.03  # image area vs page area
_BOTTOM_BAND_FRAC = 0.15  # bottom N% of the page counts as a "corner"
_CORNER_WIDTH_FRAC = 0.30  # left/right N% of the page width counts as a "corner"
_EXTREME_ASPECT_RATIO = 6.0  # very thin/wide strips are usually banners, not data

_DEFAULT_LOG_PATH = "classification_log.jsonl"


@dataclass
class ClassificationResult:
    image_id: str
    page_number: int
    category: Category
    method: Literal["heuristic", "vision"]
    reason: str


def _heuristic_classify(
    image: ExtractedImage, page_width_pt: float, page_height_pt: float
) -> ClassificationResult | None:
    """Returns a DECORATIVE result when confident, else None (needs vision)."""
    if image.is_recurring:
        return ClassificationResult(
            image_id=image.image_id,
            page_number=image.page_number,
            category="DECORATIVE",
            method="heuristic",
            reason="recurring image across >=8 slides (logo/branding)",
        )

    x0, y0, x1, y1 = image.bbox
    page_area = page_width_pt * page_height_pt
    image_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_frac = (image_area / page_area) if page_area > 0 else 0.0

    width = max(1e-6, x1 - x0)
    height = max(1e-6, y1 - y0)
    aspect_ratio = max(width / height, height / width)

    in_bottom_band = y1 >= page_height_pt * (1 - _BOTTOM_BAND_FRAC)
    in_left_corner = x1 <= page_width_pt * _CORNER_WIDTH_FRAC
    in_right_corner = x0 >= page_width_pt * (1 - _CORNER_WIDTH_FRAC)
    in_bottom_corner = in_bottom_band and (in_left_corner or in_right_corner)

    if area_frac < _SMALL_AREA_FRAC and in_bottom_corner:
        return ClassificationResult(
            image_id=image.image_id,
            page_number=image.page_number,
            category="DECORATIVE",
            method="heuristic",
            reason=f"small ({area_frac:.1%} of page) image in a bottom corner (branding position)",
        )

    if area_frac < _SMALL_AREA_FRAC and aspect_ratio >= _EXTREME_ASPECT_RATIO:
        return ClassificationResult(
            image_id=image.image_id,
            page_number=image.page_number,
            category="DECORATIVE",
            method="heuristic",
            reason=f"small, extreme aspect ratio ({aspect_ratio:.1f}:1) — likely a banner/divider",
        )

    return None


def _vision_classify(image: ExtractedImage) -> ClassificationResult:
    raw = ask_vision(_CLASSIFICATION_PROMPT, image.crop_bytes)
    token = raw.strip().upper().split()[0] if raw.strip() else ""
    if token in _VALID_CATEGORIES:
        category: Category = token  # type: ignore[assignment]
        reason = f"vision model response: {raw!r}"
    else:
        category = "DECORATIVE"
        reason = f"unparseable vision response ({raw!r}); defaulted to DECORATIVE"

    return ClassificationResult(
        image_id=image.image_id,
        page_number=image.page_number,
        category=category,
        method="vision",
        reason=reason,
    )


def _append_log(entry: ClassificationResult, log_path: str) -> None:
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_id": entry.image_id,
        "page": entry.page_number,
        "category": entry.category,
        "method": entry.method,
        "reason": entry.reason,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def classify_images(
    pages: list[PageExtraction], log_path: str = _DEFAULT_LOG_PATH
) -> dict[str, ClassificationResult]:
    """Classify every extracted image; returns {image_id: ClassificationResult}."""
    results: dict[str, ClassificationResult] = {}
    for page in pages:
        for image in page.images:
            result = _heuristic_classify(image, page.page_width_pt, page.page_height_pt)
            if result is None:
                result = _vision_classify(image)
            _append_log(result, log_path)
            results[image.image_id] = result
    return results
