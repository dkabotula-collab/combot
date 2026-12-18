"""
Chat model factory so rag_chain.py and moderator.py can keep LCEL pipe
syntax without caring about auth details.

Chat uses Gemini. Set LLM_BACKEND=gemini and GEMINI_API_KEY in .env.
GEMINI_CHAT_MODEL overrides the chat model (default gemini-3.5-flash).
"""
from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_log = logging.getLogger(__name__)

# Defaults to a different Gemini model than the vision pipeline
# (app/ingestion/vision_client.py) on purpose: Gemini's free-tier quota is
# per (project, model), so chat and PDF-extraction traffic drawing from
# separate model buckets doubles the effective daily budget instead of
# competing for the same one.
_DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash"


def _build_gemini_model(temperature: float, max_tokens: int) -> ChatGoogleGenerativeAI:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for the Gemini backend.")

    model_name = (os.getenv("GEMINI_CHAT_MODEL") or "").strip() or _DEFAULT_GEMINI_CHAT_MODEL
    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        max_output_tokens=max_tokens,
        streaming=True,
    )


def get_grounded_search_model(temperature: float = 0.0, max_tokens: int = 2048):
    """Gemini model with built-in Google Search grounding, or None.

    Responses carry response_metadata["grounding_metadata"] listing the pages
    actually used.
    """
    try:
        return _build_gemini_model(temperature, max_tokens).bind_tools([{"google_search": {}}])
    except Exception as exc:
        _log.warning("Gemini grounded search unavailable: %s", exc)
        return None


def get_chat_model(temperature: float = 0.0, max_tokens: int = 2048) -> BaseChatModel:
    """Returns the Gemini chat model.

    max_tokens defaults to 2048 so prompt + completion fit in typical
    context windows (8k–16k). Requesting max_tokens equal to the full context
    length causes 400s once any prompt tokens are present.
    """
    backend = os.getenv("LLM_BACKEND", "gemini").strip().lower()
    if backend != "gemini":
        raise RuntimeError(
            f"Unknown LLM_BACKEND={backend!r}; expected 'gemini'"
        )
    return _build_gemini_model(temperature, max_tokens)
