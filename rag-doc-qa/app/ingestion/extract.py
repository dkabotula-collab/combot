"""PDF extraction only: per-page 300 DPI raster render, embedded raster
images with bounding boxes, the raw text layer, and cross-deck perceptual-
hash dedup of recurring images (logos). No classification or LLM calls here
— see classify.py.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import imagehash
from PIL import Image

PAGE_RENDER_DPI = 300
# An image appearing on this many distinct pages is almost certainly a
# recurring logo/branding element, flagged here before classification ever
# sees it.
RECURRING_MIN_PAGES = 8
# Recompression/resizing of the same logo shifts a perceptual hash by a few
# bits, so near-duplicates within this Hamming distance are grouped together
# rather than requiring an exact hash match.
_PHASH_HAMMING_THRESHOLD = 6
# Skip 1x1 tracking pixels / hairline dividers entirely — too small to be
# any of TABLE/DIAGRAM/CHART/DECORATIVE in a meaningful sense.
_MIN_IMAGE_SIDE_PX = 20


@dataclass
class ExtractedImage:
    image_id: str  # stable per-PDF id, e.g. "p3_x42"
    page_number: int
    xref: int
    bbox: tuple[float, float, float, float]  # PDF points: (x0, y0, x1, y1)
    raw_bytes: bytes  # original embedded image bytes (used for phash dedup)
    crop_bytes: bytes  # high-res PNG crop from the 300 DPI page render
    ext: str
    width: int
    height: int
    phash: imagehash.ImageHash | None
    is_recurring: bool = False


@dataclass
class PageExtraction:
    page_number: int
    text: str
    page_png: bytes
    page_width_pt: float
    page_height_pt: float
    images: list[ExtractedImage] = field(default_factory=list)


def _render_page_png(page: fitz.Page, dpi: int) -> bytes:
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    return pix.tobytes("png")


def _phash_bytes(image_bytes: bytes) -> imagehash.ImageHash | None:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return imagehash.phash(img.convert("RGB"))
    except Exception:
        return None


def _extract_images_for_page(
    page: fitz.Page, pdf: fitz.Document, page_render: Image.Image, dpi: int
) -> list[ExtractedImage]:
    """Locate embedded raster images via PyMuPDF, then crop the high-res page
    render at each image's placement rect. Cropping from the 300 DPI render
    (rather than using the raw embedded bytes directly) gives classification
    and extraction the same legibility boost the full-page render exists
    for, even when the embedded image itself is low resolution.
    """
    zoom = dpi / 72.0
    images: list[ExtractedImage] = []
    seen_xrefs: set[int] = set()

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        if not rects:
            continue

        try:
            extracted = pdf.extract_image(xref)
        except Exception:
            continue
        raw_bytes = extracted.get("image")
        if not raw_bytes:
            continue

        phash = _phash_bytes(raw_bytes)
        multi_placement = len(rects) > 1

        for i, rect in enumerate(rects):
            width_px = int(rect.width)
            height_px = int(rect.height)
            if width_px < _MIN_IMAGE_SIDE_PX or height_px < _MIN_IMAGE_SIDE_PX:
                continue

            crop_box = (
                max(0, int(rect.x0 * zoom)),
                max(0, int(rect.y0 * zoom)),
                min(page_render.width, int(rect.x1 * zoom)),
                min(page_render.height, int(rect.y1 * zoom)),
            )
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                continue

            buf = io.BytesIO()
            page_render.crop(crop_box).save(buf, format="PNG")

            suffix = f"_{i}" if multi_placement else ""
            images.append(
                ExtractedImage(
                    image_id=f"p{page.number + 1}_x{xref}{suffix}",
                    page_number=page.number + 1,
                    xref=xref,
                    bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                    raw_bytes=raw_bytes,
                    crop_bytes=buf.getvalue(),
                    ext=extracted.get("ext", "png"),
                    width=width_px,
                    height=height_px,
                    phash=phash,
                )
            )

    return images


def _mark_recurring_images(pages: list[PageExtraction]) -> None:
    """Group images by perceptual hash across the whole deck and flag every
    image in a group spanning >= RECURRING_MIN_PAGES distinct pages."""
    all_images = [img for p in pages for img in p.images if img.phash is not None]

    groups: list[list[ExtractedImage]] = []
    for img in all_images:
        for group in groups:
            if img.phash - group[0].phash <= _PHASH_HAMMING_THRESHOLD:
                group.append(img)
                break
        else:
            groups.append([img])

    for group in groups:
        distinct_pages = {img.page_number for img in group}
        if len(distinct_pages) >= RECURRING_MIN_PAGES:
            for img in group:
                img.is_recurring = True


def extract_pdf(file_path: str) -> list[PageExtraction]:
    pdf = fitz.open(file_path)
    pages: list[PageExtraction] = []

    try:
        for page in pdf:
            page_png = _render_page_png(page, PAGE_RENDER_DPI)
            page_render = Image.open(io.BytesIO(page_png)).convert("RGB")
            images = _extract_images_for_page(page, pdf, page_render, PAGE_RENDER_DPI)
            pages.append(
                PageExtraction(
                    page_number=page.number + 1,
                    text=page.get_text(),
                    page_png=page_png,
                    page_width_pt=page.rect.width,
                    page_height_pt=page.rect.height,
                    images=images,
                )
            )
    finally:
        pdf.close()

    _mark_recurring_images(pages)
    return pages
