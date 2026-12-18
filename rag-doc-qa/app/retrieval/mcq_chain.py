"""NBME-style MCQ generation grounded in retrieved document chunks.

LLM + retrieval only — no file I/O.
"""

import json
import re

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.llm_backend import get_chat_model
from app.vectorstore.chroma_store import get_multi_retriever, list_collections

load_dotenv()

_OPTION_LABELS = ("A", "B", "C", "D", "E")
_CHUNKS_PER_COLLECTION = 6
_MAX_CHUNKS = 14
_MAX_CHUNK_CHARS = 1500
_MAX_ATTEMPTS = 2

_MCQ_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a medical item writer following NBME item-writing guidelines.",
        ),
        (
            "human",
            """Using ONLY the source material below, write {n} single-best-answer MCQs.

Rules:
- Clinical vignette stem with age, sex, setting, history, vitals, exam, and relevant labs
- One clear lead-in question, answerable without seeing the options
- 5 homogeneous options, plausible distractors based on common misconceptions
- No "all/none of the above", no negative stems, no absolute terms
- Correct answer must not be longer or more detailed than distractors
- Every fact in the key and explanation must be supported by the sources
- Cite source_chunk_ids

Topic: {topic} | Difficulty: {difficulty} | Task type: {task}

SOURCES:
{retrieved_chunks}

Return ONLY valid JSON (no markdown fences, no commentary) matching this schema:
{{"questions": [
  {{"stem": "clinical vignette",
    "lead_in": "one clear question",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."}},
    "correct": "one of A-E",
    "explanation": "why the key is right and why the distractors are wrong",
    "source_chunk_ids": ["C1"]}}
]}}""",
        ),
    ]
)

_chain = None


def _get_chain():
    global _chain
    if _chain is None:
        llm = get_chat_model(temperature=0.4, max_tokens=32768)
        _chain = _MCQ_PROMPT | llm | StrOutputParser()
    return _chain


def _format_chunks(topic: str, collection_names: list[str]) -> tuple[str, dict[str, dict]]:
    retrieve = get_multi_retriever(collection_names, k=_CHUNKS_PER_COLLECTION)
    docs = retrieve(topic)

    seen: set[str] = set()
    blocks: list[str] = []
    index: dict[str, dict] = {}
    for doc in docs:
        text = doc.page_content.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        chunk_id = f"C{len(blocks) + 1}"
        index[chunk_id] = {
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page") or doc.metadata.get("source_page"),
        }
        blocks.append(f"[{chunk_id}] {text[:_MAX_CHUNK_CHARS]}")
        if len(blocks) >= _MAX_CHUNKS:
            break
    return "\n\n".join(blocks), index


def _extract_json(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {"questions": _salvage_questions(cleaned)}


def _salvage_questions(text: str) -> list[dict]:
    """Recover the complete question objects from a truncated/malformed
    response (e.g. the model hit its token limit mid-way through question N)."""
    marker = text.find('"questions"')
    bracket = text.find("[", marker) if marker != -1 else -1
    if bracket == -1:
        raise ValueError("No questions array found in model output.")

    decoder = json.JSONDecoder()
    pos, items = bracket + 1, []
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        items.append(obj)
    if not items:
        raise ValueError("Model output was truncated before any question completed.")
    return items


def _validate(item: dict, valid_chunk_ids: set[str]) -> dict | None:
    options = item.get("options")
    if not isinstance(options, dict):
        return None
    options = {k.strip().upper(): str(v).strip() for k, v in options.items()}
    if set(options) != set(_OPTION_LABELS) or not all(options.values()):
        return None

    correct = str(item.get("correct", "")).strip().upper()[:1]
    stem = str(item.get("stem", "")).strip()
    lead_in = str(item.get("lead_in", "")).strip()
    if correct not in options or not stem or not lead_in:
        return None

    cited = [c for c in item.get("source_chunk_ids", []) if c in valid_chunk_ids]
    return {
        "stem": stem,
        "lead_in": lead_in,
        "options": {label: options[label] for label in _OPTION_LABELS},
        "correct": correct,
        "explanation": str(item.get("explanation", "")).strip(),
        "source_chunk_ids": cited,
    }


def generate_mcqs(
    topic: str,
    n: int = 5,
    difficulty: str = "medium",
    task: str = "diagnosis",
    collection_names: list[str] | None = None,
) -> dict:
    """Return {"questions": [...], "sources": {chunk_id: {source, page}}}."""
    collection_names = collection_names or list_collections()
    chunks_text, chunk_index = _format_chunks(topic, collection_names)
    if not chunks_text:
        raise ValueError("No relevant material found in the uploaded documents for that topic.")

    valid_ids = set(chunk_index)
    chain = _get_chain()
    questions: list[dict] = []
    last_error: Exception | None = None

    for _ in range(_MAX_ATTEMPTS):
        try:
            raw = chain.invoke(
                {
                    "n": n,
                    "topic": topic,
                    "difficulty": difficulty,
                    "task": task,
                    "retrieved_chunks": chunks_text,
                }
            )
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            continue

        for item in parsed.get("questions", []):
            valid = _validate(item, valid_ids) if isinstance(item, dict) else None
            if valid:
                questions.append(valid)
        if questions:
            break

    if not questions:
        raise ValueError(f"Could not generate valid MCQs. {last_error or ''}".strip())

    return {"questions": questions[:n], "sources": chunk_index}
