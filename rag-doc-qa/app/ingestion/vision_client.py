"""Shared Gemini vision-model client for the PDF table/diagram/chart pipeline
(classify.py, extractors/*).

This intentionally deviates from the project-wide ChatOpenAI/gpt-4o-mini
default in .cursorrules — done on explicit user instruction so image
classification and type-specific extraction use a Gemini vision model
instead. Set GEMINI_API_KEY (required) and GEMINI_VISION_MODEL (optional
override) in .env.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import time

from dotenv import load_dotenv
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_log = logging.getLogger(__name__)

# Vision-capable Gemini model for PDF classification/extraction. Override via
# GEMINI_VISION_MODEL if a different Gemini model id is preferred.
_DEFAULT_MODEL = "gemini-4-hydrogen"

# A single deck can need dozens of vision calls (classify + type-specific
# extraction per non-decorative image), which is easy to bump into free-tier
# per-minute/per-day quotas. Retry rate-limit errors with backoff instead of
# aborting the whole PDF's ingestion over one throttled call.
_MAX_RATE_LIMIT_RETRIES = 3
_RATE_LIMIT_BACKOFF_SECONDS = 5.0
_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return float(match.group(1))
    return _RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt)


def _invoke_with_retry(llm: BaseChatModel, messages: list):
    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return llm.invoke(messages)
        except ModelRateLimitError as exc:
            if attempt >= _MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _retry_delay_seconds(exc, attempt)
            _log.warning("Gemini rate-limited (attempt %d/%d); retrying in %.1fs", attempt + 1, _MAX_RATE_LIMIT_RETRIES, delay)
            time.sleep(delay)

_vision_llm: BaseChatModel | None = None


def _get_vision_llm() -> BaseChatModel:
    global _vision_llm
    if _vision_llm is None:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is required in .env for image classification/extraction."
            )
        model_name = (os.getenv("GEMINI_VISION_MODEL") or "").strip() or _DEFAULT_MODEL
        _vision_llm = ChatGoogleGenerativeAI(model=model_name, api_key=api_key, temperature=0)
    return _vision_llm


def _image_to_data_url(image_bytes: bytes, mime_type: str = "image/png") -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def _image_message(prompt: str, image_bytes: bytes, mime_type: str) -> HumanMessage:
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": _image_to_data_url(image_bytes, mime_type)},
        ]
    )


def _response_text(content) -> str:
    """Newer langchain-core versions can return message.content as a list of
    content blocks (e.g. [{"type": "text", "text": "..."}]) instead of a
    plain string; normalize either shape to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content or "").strip()


def ask_vision(prompt: str, image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Single-turn vision call: prompt + one image, returns the text response."""
    response = _invoke_with_retry(_get_vision_llm(), [_image_message(prompt, image_bytes, mime_type)])
    return _response_text(response.content)


def ask_vision_followup(
    prompt: str,
    image_bytes: bytes,
    first_response: str,
    followup: str,
    mime_type: str = "image/png",
) -> str:
    """Two-turn vision call — used by the chart extractor's malformed-JSON retry."""
    messages = [
        _image_message(prompt, image_bytes, mime_type),
        AIMessage(content=first_response),
        HumanMessage(content=followup),
    ]
    response = _invoke_with_retry(_get_vision_llm(), messages)
    return _response_text(response.content)
