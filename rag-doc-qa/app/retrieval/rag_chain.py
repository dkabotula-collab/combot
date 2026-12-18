import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor, wait

from dotenv import load_dotenv
from ddgs import DDGS
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.llm_backend import get_chat_model, get_grounded_search_model
from app.retrieval.moderator import moderate
from app.vectorstore.chroma_store import get_multi_retriever, get_title_slide, rank_collections

load_dotenv()

# Loose phrase (not an exact-match requirement) used to detect when the model
# couldn't find an answer in the context, so we can optionally fall back to a
# web search. Matched with a substring check, not equality.
_NO_INFO_PHRASE = "don't have enough information"
_NO_CONTEXT_PHRASES = (
    _NO_INFO_PHRASE,
    "do not have enough information",
    "not enough information in the provided documents",
    "provided context does not",
    "context doesn't cover",
    "context does not cover",
)
_REPETITION_PHRASE = "the model got stuck in a repetition loop"
# Patterns that indicate the model echoed the format template instead of filling it in.
# Word boundaries on "option" prevent false-positives on "A. Optional..." etc.
_TEMPLATE_ECHO_PATTERN = re.compile(
    r"question\s+n(?:\s*[_#\s]*n)+|question\s+text|\b[ab]\.\s+option\b",
    re.IGNORECASE,
)
_DIRECT_QUERY_PATTERN = re.compile(
    r"\bmcqs?\b|multiple[\s-]+choice|quiz\s+questions?",
    re.IGNORECASE,
)
_EXPOSED_REASONING_PATTERN = re.compile(
    r"^\s*(?:<[^>]+>\s*)*(?:"
    r"the user (?:wants|asked|is asking|has requested)\b"
    r"|i need to\b"
    r"|here(?:'s| is) (?:a |the )?(?:thinking|reasoning) process\b"
    r")",
    re.IGNORECASE,
)
_DIRECT_ATTEMPTS = 3
_DIRECT_FAILURE_MESSAGE = (
    "I couldn't generate a stable answer for that request. "
    "Please try again or make the request more specific."
)

_TEMPERATURE = 0.15

_NO_LATEX = """

FORMATTING OF SYMBOLS: The chat window cannot render LaTeX. Never use LaTeX or math markup: no
dollar signs around text, no backslash commands, no carets or braces for superscripts. Write
plain Unicode instead: arrows as →, Greek letters as α β γ δ, superscripts and subscripts as
Ca²⁺, Na⁺, K⁺, H₂O, CO₂, and 17α-hydroxyprogesterone, ≥ ≤ ± × for operators."""

_RAG_SYSTEM_PROMPT = """You are a knowledgeable, helpful medical assistant.
Answer the user's question using the provided context.

Return ONLY the polished final answer. Never reveal analysis, reasoning, planning, context
scanning, self-review, or a "thinking process". Start directly with the answer.

Use concise, readable markdown:
- For broad medication questions, group medicines by drug class and put representative examples
  on the same bullet. Do not list a medicine separately and then repeat it under its class.
- When the user names headings or columns, follow that layout exactly and finish it. Use each
  requested heading (for example Drug, MOA, Class, Side Effects, Drug-Specific Side Effects,
  Contraindications, Clinical Uses) for every drug, and do not stop after the first few drugs
  or the first few headings.
- Use a short introduction followed by clean bullets. Use a table only when comparison across
  consistent attributes would genuinely be clearer, or when the user asked for columns.
- Do not leave empty labels or dangling colons.
- Distinguish type 1 from type 2 diabetes when relevant, and add one brief note that treatment
  choice depends on the individual; do not bury the answer in disclaimers.

If the context doesn't cover the question at all, only say that you don't have enough information
in the provided documents and briefly say why."""
_RAG_SYSTEM_PROMPT += _NO_LATEX

_WEB_SYSTEM_PROMPT = """You are a knowledgeable and friendly medical assistant.
The uploaded documents did not cover this topic. Start your reply with:
"The uploaded documents did not cover this topic. Based on web search:"

Then answer clearly and naturally using markdown — bold key terms, use bullet points for lists, keep it scannable.
Cite each fact inline with [web: <url>] using the URLs from the search results.
Only use URLs copied exactly, character for character, from the search results. Never invent,
shorten, modify, or guess a URL. If no search result URL fits a fact, cite nothing for it."""
_WEB_SYSTEM_PROMPT += _NO_LATEX

_DIRECT_SYSTEM_PROMPT = """You are a knowledgeable, helpful medical assistant.
Answer the user's request directly from your general medical knowledge without relying on
uploaded-document context. Clearly avoid claiming that the answer came from the uploaded
documents.

SCOPE: You only help with medicine, health, anatomy, physiology, pathology, pharmacology,
biomedical science, and medical-exam study. If the request is about anything else (for example
technology, software, browsers, sports, entertainment, general trivia, coding, or politics),
do NOT answer it. Reply with exactly this sentence and nothing else:
"I can only help with medical and course-related questions. Please ask something about medicine or your course materials."

Return ONLY the polished final answer. Never reveal analysis, reasoning, planning, self-review,
or a "thinking process". Start directly with the answer.

Use concise, readable markdown. For broad medication questions, group medicines by drug class
with representative examples on the same bullet; do not repeat a medicine separately from its
class or leave empty labels. When the user names headings or columns, use those headings for
every drug and finish every heading before you stop. Use a table only for a real comparison
or when the user asked for columns. For MCQ or quiz requests,
generate complete questions with answer choices, identify the correct answer, and include a
concise explanation. Keep medical information educational and encourage professional clinical
judgment where appropriate."""
_DIRECT_SYSTEM_PROMPT += _NO_LATEX

_MCQ_SYSTEM_PROMPT = """You create accurate medical multiple-choice questions for exam practice.
Return ONLY finished MCQs. Do not describe the request, plan questions, show drafts, explain your
reasoning process, or review your work.

NEVER write placeholder words like "Question text", "Option", or "Question N" — always replace
them with real medical content.

Unless the user requests another number, create exactly 5 questions. Each question must have four
answer choices (A–D), one correct answer identified with its letter and full text, and one concise
explanation. Start immediately with "### Question 1".

Follow this structure exactly — model your output on this example:

### Question 1
Which of the following best describes the mechanism of action of metformin?

A. Stimulates insulin secretion from pancreatic beta cells
B. Inhibits hepatic glucose production and increases insulin sensitivity
C. Blocks sodium-glucose cotransporter 2 in the proximal tubule
D. Activates GLP-1 receptors to slow gastric emptying

**Correct answer: B. Inhibits hepatic glucose production and increases insulin sensitivity**

**Explanation:** Metformin primarily suppresses hepatic gluconeogenesis and improves peripheral insulin sensitivity without causing hypoglycemia.

Continue with ### Question 2, ### Question 3, and so on in the same format.

Keep questions clinically accurate, unambiguous, educational, and appropriate for the requested
topic and difficulty."""
_MCQ_SYSTEM_PROMPT += _NO_LATEX

# Lazily constructed so FastAPI can start (and accept uploads) even if the
# LLM backend is briefly unreachable during import.
_llm: BaseChatModel | None = None
_direct_llm: BaseChatModel | None = None


def _get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        # 2048 cuts off multi-drug answers (MOA, class, side effects,
        # contraindications, clinical uses) in the middle of the list.
        _llm = get_chat_model(temperature=_TEMPERATURE, max_tokens=16384)
    return _llm


def _get_direct_llm() -> BaseChatModel:
    global _direct_llm
    if _direct_llm is None:
        _direct_llm = get_chat_model(temperature=0.4, max_tokens=16384)
    return _direct_llm


_rag_prompt = ChatPromptTemplate.from_messages([
    ("system", _RAG_SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

_web_prompt = ChatPromptTemplate.from_messages([
    ("system", _WEB_SYSTEM_PROMPT),
    ("human", "Web search results:\n{context}\n\nQuestion: {question}"),
])

_direct_prompt = ChatPromptTemplate.from_messages([
    ("system", _DIRECT_SYSTEM_PROMPT),
    ("human", "{question}"),
])

_mcq_prompt = ChatPromptTemplate.from_messages([
    ("system", _MCQ_SYSTEM_PROMPT),
    ("human", "{question}"),
])

def _should_answer_directly(question: str) -> bool:
    return bool(_DIRECT_QUERY_PATTERN.search(question))


def _has_no_context(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _NO_CONTEXT_PHRASES)


def _has_ngram_repetition(text: str, n: int = 8, threshold: int = 4) -> bool:
    """Return True when any n-gram of words appears ≥ threshold times."""
    words = text.lower().split()
    if len(words) < n * threshold:
        return False
    ngrams: dict[tuple, int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        ngrams[gram] = ngrams.get(gram, 0) + 1
        if ngrams[gram] >= threshold:
            return True
    return False


def _has_repetition_failure(answer: str) -> bool:
    return (
        _REPETITION_PHRASE in answer.lower()
        or bool(_TEMPLATE_ECHO_PATTERN.search(answer))
        or _has_ngram_repetition(answer)
    )


def _has_exposed_reasoning(answer: str) -> bool:
    return bool(_EXPOSED_REASONING_PATTERN.match(answer))


def _generate_direct_answer(question: str) -> str:
    """Generate a validated direct answer, retrying unstable model output."""
    prompt = _mcq_prompt if _should_answer_directly(question) else _direct_prompt
    direct_chain = prompt | _get_direct_llm() | StrOutputParser()
    for _ in range(_DIRECT_ATTEMPTS):
        answer = direct_chain.invoke({"question": question}).strip()
        if (
            answer
            and not _has_repetition_failure(answer)
            and not _has_exposed_reasoning(answer)
        ):
            return answer
    return _DIRECT_FAILURE_MESSAGE


def _format_context(docs) -> str:
    parts = []
    for doc in docs:
        meta = doc.metadata
        file_type = meta.get("file_type", "")
        source = meta.get("source", "unknown")
        if file_type == "pdf":
            header = f"[source: {source}, page {meta.get('page', '?')}]"
        elif file_type == "pptx":
            header = f"[source: {source}, slide {meta.get('slide', '?')}]"
        else:
            header = f"[source: {source}]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


_GROUNDED_SYSTEM_PROMPT = """You are a knowledgeable and friendly medical assistant.
The uploaded documents did not cover this topic. Use Google Search to find current,
reliable information, and start your reply with:
"The uploaded documents did not cover this topic. Based on web search:"

Then answer clearly and naturally using markdown — bold key terms, use bullet points for lists,
keep it scannable. Do not write URLs yourself; sources are attached automatically."""
_GROUNDED_SYSTEM_PROMPT += _NO_LATEX

_grounded_web_prompt = ChatPromptTemplate.from_messages([
    ("system", _GROUNDED_SYSTEM_PROMPT),
    ("human", "{question}"),
])


def _chunk_text(content) -> str:
    """Flatten a message chunk's content (str or list of blocks) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else (b.get("text", "") if isinstance(b, dict) else "")
            for b in content
        )
    return ""


def _grounded_sources(chunk) -> list[dict]:
    """Extract web pages from Gemini grounding metadata on a streamed chunk."""
    meta = (getattr(chunk, "response_metadata", None) or {}).get("grounding_metadata") or {}
    sources = []
    for gc in meta.get("grounding_chunks") or []:
        web = (gc or {}).get("web") or {}
        if web.get("uri"):
            sources.append({"href": web["uri"], "title": web.get("title") or web["uri"]})
    return sources


def _dedupe_sources(sources: list[dict]) -> list[dict]:
    """Drop duplicate links; Gemini's grounding links are used as-is (no checks)."""
    seen, out = set(), []
    for s in sources:
        if s["href"] not in seen:
            seen.add(s["href"])
            out.append(s)
    return out[:6]


def _url_is_alive(url: str, timeout: float = 5.0) -> bool:
    """Return True if the URL answers with a non-error status (not 4xx/5xx)."""
    if not url.startswith(("http://", "https://")):
        return False
    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGLinkCheck/1.0)"}
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status < 400
        except urllib.error.HTTPError as e:
            # Some sites reject HEAD; retry with GET. 401/403 mean the page exists
            # but blocks bots, so keep those.
            if e.code in (401, 403, 429):
                return True
            if method == "HEAD" and e.code in (405, 501):
                continue
            return False
        except Exception:
            return False
    return False


def _web_search_context(question: str, max_results: int = 5) -> tuple[str, list[dict]]:
    """Run a DuckDuckGo search and return formatted context + raw result metadata."""
    with DDGS() as ddgs:
        # Over-fetch so enough results remain after dropping dead links.
        candidates = list(ddgs.text(question, max_results=max_results * 3))

    # Hard 5s overall budget; links that haven't answered by then are dropped.
    pool = ThreadPoolExecutor(max_workers=len(candidates) or 1)
    futures = [pool.submit(_url_is_alive, r.get("href", ""), 4.0) for r in candidates]
    wait(futures, timeout=5)
    pool.shutdown(wait=False, cancel_futures=True)
    results = [
        r for r, f in zip(candidates, futures) if f.done() and not f.exception() and f.result()
    ][:max_results]

    parts = []
    for r in results:
        parts.append(f"[web: {r.get('href', '')}]\n{r.get('title', '')}: {r.get('body', '')}")

    return "\n\n".join(parts), results


# ── Relevant lecture titles ───────────────────────────────────────────────────

# A title slide lists the title first, then presenters/credits/course info.
# Stop reading lines at the first one that looks like that second part.
_CREDIT_LINE = re.compile(
    r"\b(?:developed|presented|created|prepared|edited)\s+by\b|\bby:|\bph\.?\s?d\b|\bd\.?v\.?m\b"
    r"|\bm\.?d\.?\b|\bprofessor\b|\bdepartment\b|\bblock\s*\d|\bindependent study\b"
    r"|\b(?:20\d\d)\b|\bcollege\b|\buniversity\b|@",
    re.IGNORECASE,
)
_JOINS_NEXT = re.compile(r"(?:\band|\bof|\bthe|&|,|-|–|—)\s*$", re.IGNORECASE)


def _title_from_slide(meta_title: str, text: str, fallback: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    kept: list[str] = []
    for ln in lines[:6]:
        if _CREDIT_LINE.search(ln) and kept:
            break
        if _CREDIT_LINE.search(ln):  # credit line first: skip it, keep looking
            continue
        if len(ln) > 120:
            break
        kept.append(ln)
        if len(kept) >= 3:
            break
    title = ""
    for ln in kept:
        title = f"{title} {ln}" if title and _JOINS_NEXT.search(title) else (
            f"{title} — {ln}" if title else ln
        )
    if not title:
        mt = (meta_title or "").strip()
        title = mt if mt and mt.lower() != "untitled" else ""
    return title or fallback


def _relevant_lecture_titles(question: str, collection_names: list[str]) -> list[str]:
    """Titles (from each lecture's title slide) of the lectures closest to the question."""
    titles: list[str] = []
    for name in rank_collections(question, collection_names):
        meta_title, text = get_title_slide(name)
        fallback = name.replace("_", " ").strip().title()
        title = _title_from_slide(meta_title, text, fallback)
        if title not in titles:
            titles.append(title)
    return titles


# ── Short chat memory (single-call sentinel) ──────────────────────────────────
#
# Each chat session keeps a small memory: the questions asked (verbatim), one short
# note per earlier answer, and the latest exchange. It is NOT sent on every turn.
# When a session has memory, the answer prompt carries one extra rule: if the question
# cannot be answered without the earlier conversation, reply with only NEED_MEMORY.
# Only then is the question re-run with the memory (a second call).

_MEMORY_SENTINEL = "NEED_MEMORY"
_NEED_MEMORY_PATTERN = re.compile(r"^\W*need[_\s-]?memory", re.IGNORECASE)
_MEMORY_MAX_QUESTIONS = 15
_MEMORY_MAX_NOTES = 8
_MEMORY_QUESTION_CHARS = 200
_MEMORY_NOTE_CHARS = 200
_MEMORY_LAST_ANSWER_CHARS = 1500

_SENTINEL_RULE = """

FIRST CHECK (before anything else): you cannot see the earlier conversation. If the question
depends on it (for example "it", "that", "the second one", "what about its side effects",
"what did I ask before", "explain more") and cannot be answered on its own, reply with exactly
NEED_MEMORY and nothing else. If unsure, reply NEED_MEMORY. Otherwise ignore this check and
answer normally."""

_MEMORY_USE_RULE = """

CONVERSATION MEMORY is provided below the context. Use it to resolve what the student means
in a follow-up, and to answer questions about the conversation itself (what they asked
before, what you said). Answer course questions from the context; use the memory only for
the conversation. Do not mention the word "memory"."""

_rag_prompt_with_check = ChatPromptTemplate.from_messages([
    ("system", _RAG_SYSTEM_PROMPT + _SENTINEL_RULE),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

_rag_prompt_with_memory = ChatPromptTemplate.from_messages([
    ("system", _RAG_SYSTEM_PROMPT + _MEMORY_USE_RULE),
    ("human", "Conversation memory:\n{memory}\n\nContext:\n{context}\n\nQuestion: {question}"),
])

_NOTE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Write ONE short line (at most 25 words) with the key facts of this answer, to be used "
     "as chat memory. Plain text, no markdown, no preamble."),
    ("human", "Question: {question}\n\nAnswer: {answer}"),
])

_note_llm: BaseChatModel | None = None


def _get_note_llm() -> BaseChatModel:
    global _note_llm
    if _note_llm is None:
        _note_llm = get_chat_model(temperature=0.0, max_tokens=1024)
    return _note_llm


def _load_memory(raw: str | None) -> dict:
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {
        "questions": [q for q in data.get("questions", []) if isinstance(q, str)],
        "notes": [n for n in data.get("notes", []) if isinstance(n, str)],
        "last": data.get("last") if isinstance(data.get("last"), dict) else None,
    }


def format_memory(raw: str | None) -> str:
    """Stored memory -> short text for the prompt ('' when the session has none yet)."""
    mem = _load_memory(raw)
    if not mem["questions"]:
        return ""
    lines = ["Questions the student asked so far (oldest first):"]
    lines += [f"{i}. {q}" for i, q in enumerate(mem["questions"], 1)]
    if mem["notes"]:
        lines.append("Key points from earlier answers:")
        lines += [f"- {n}" for n in mem["notes"]]
    last = mem["last"]
    if last and last.get("q"):
        lines.append("Most recent exchange:")
        lines.append(f"Student: {last['q']}")
        lines.append(f"Assistant: {last.get('a', '')}")
    return "\n".join(lines)


def update_memory(raw: str | None, question: str, answer: str) -> str:
    """Add this exchange to the session memory; returns the new stored JSON string.

    The question is kept verbatim. One short LLM call writes a one-line note of the
    answer; if it fails, only the question and latest exchange are kept.
    """
    mem = _load_memory(raw)
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        return json.dumps(mem)

    note = ""
    try:
        note = (
            (_NOTE_PROMPT | _get_note_llm() | StrOutputParser())
            .invoke({"question": question, "answer": answer[:3000]})
            .strip()
            .replace("\n", " ")
        )
    except Exception:
        logging.exception("memory note failed")

    mem["questions"] = (mem["questions"] + [question[:_MEMORY_QUESTION_CHARS]])[
        -_MEMORY_MAX_QUESTIONS:
    ]
    if len(note) >= 15:
        mem["notes"] = (mem["notes"] + [f"{question[:60]}: {note[:_MEMORY_NOTE_CHARS]}"])[
            -_MEMORY_MAX_NOTES:
        ]
    mem["last"] = {"q": question[:_MEMORY_QUESTION_CHARS], "a": answer[:_MEMORY_LAST_ANSWER_CHARS]}
    return json.dumps(mem)


def _is_need_memory(answer: str) -> bool:
    return bool(_NEED_MEMORY_PATTERN.match(answer))


def _followup_query(question: str, raw_memory: str) -> str:
    """Question plus the previous question, so retrieval/web search can find the topic."""
    questions = _load_memory(raw_memory)["questions"]
    if not questions:
        return question
    return f"{question} (earlier question: {questions[-1]})"


# ── Streaming entry point (used by /chat SSE endpoint) ───────────────────────

def ask_stream(
    question: str,
    collection_names: list[str],
    k: int = 5,
    search_web: bool = False,
    memory: str | None = None,
) -> Generator[dict, None, None]:
    """
    Yields SSE event dicts:
      {"type": "token",  "content": str}          — one token of the answer
      {"type": "clear"}                            — reset answer (before web fallback)
      {"type": "done",   "sources": [...],
                         "web_sources": [...]}     — final metadata event
      {"type": "error",  "content": str}           — on unexpected failure
    """
    guard = moderate(question)
    standalone = question

    # Ambiguous "review" labels used to show a clarify message. Fall back to a
    # direct LLM answer instead so routine questions aren't blocked when the
    # classifier is unsure.
    if guard["decision"] == "review":
        answer = _generate_direct_answer(standalone)
        yield {"type": "token", "content": answer}
        yield {
            "type": "done",
            "sources": [],
            "direct_answer": True,
            "moderation_fallback": True,
        }
        return

    if guard["decision"] != "allow":
        yield {"type": "token", "content": guard["message"]}
        yield {"type": "done", "sources": [], "moderated": True}
        return

    if _should_answer_directly(question):
        answer = _generate_direct_answer(standalone)
        yield {"type": "token", "content": answer}
        yield {
            "type": "done",
            "sources": [],
            "direct_answer": True,
        }
        return

    retrieve = get_multi_retriever(collection_names, k)
    source_docs = retrieve(standalone)
    formatted_context = _format_context(source_docs)

    memory_text = format_memory(memory)

    def _stream_answer(chain, inputs, state, check_sentinel):
        # Hold back the start of the answer so a short "not found in documents"
        # reply (or the NEED_MEMORY marker) is never shown to the user.
        for chunk in chain.stream(inputs):
            state["full"] += chunk
            if check_sentinel and _is_need_memory(state["full"]):
                state["needs_memory"] = True
                return
            if state["sent"] == 0 and (
                len(state["full"]) < 200 or _has_no_context(state["full"])
            ):
                continue
            yield {"type": "token", "content": state["full"][state["sent"]:]}
            state["sent"] = len(state["full"])

    state = {"full": "", "sent": 0, "needs_memory": False}
    # Only sessions that already have memory carry the NEED_MEMORY check.
    first_prompt = _rag_prompt_with_check if memory_text else _rag_prompt
    yield from _stream_answer(
        first_prompt | _get_llm() | StrOutputParser(),
        {"context": formatted_context, "question": standalone},
        state,
        check_sentinel=bool(memory_text),
    )

    if state["needs_memory"]:
        # Second call: the question needs the earlier conversation. Search with the
        # previous question added, and give the model the memory.
        standalone = _followup_query(question, memory)
        source_docs = retrieve(standalone)
        state = {"full": "", "sent": 0, "needs_memory": False}
        yield from _stream_answer(
            _rag_prompt_with_memory | _get_llm() | StrOutputParser(),
            {
                "memory": memory_text,
                "context": _format_context(source_docs),
                "question": question,
            },
            state,
            check_sentinel=False,
        )

    full_answer = state["full"]
    sent_len = state["sent"]

    no_context = _has_no_context(full_answer)
    if not (_has_repetition_failure(full_answer) or no_context) and sent_len < len(full_answer):
        yield {"type": "token", "content": full_answer[sent_len:]}
    if _has_repetition_failure(full_answer) or (no_context and not search_web):
        # Discard the incomplete/ungrounded RAG answer and retry once without
        # document context. Do not recurse: the direct attempt is returned as-is.
        yield {"type": "clear"}
        answer = _generate_direct_answer(standalone)
        yield {"type": "token", "content": answer}
        yield {
            "type": "done",
            "sources": [],
            "direct_answer": True,
        }
    elif search_web and no_context:
        # Signal the client to discard the sentinel and start fresh
        yield {"type": "clear"}
        web_results = None
        grounded_llm = get_grounded_search_model()
        if grounded_llm is not None:
            emitted = False
            try:
                grounded_chain = _grounded_web_prompt | grounded_llm
                found: list[dict] = []
                for chunk in grounded_chain.stream({"question": standalone}):
                    text = _chunk_text(chunk.content)
                    if text:
                        emitted = True
                        yield {"type": "token", "content": text}
                    found.extend(_grounded_sources(chunk))
                if emitted:
                    web_results = _dedupe_sources(found)
            except Exception:
                logging.exception("Gemini grounded search failed; using DuckDuckGo")
                if emitted:
                    yield {"type": "clear"}
                web_results = None

        if web_results is None:
            web_context, web_results = _web_search_context(standalone)
            web_chain = _web_prompt | _get_llm() | StrOutputParser()
            for chunk in web_chain.stream({
                "context": web_context,
                "question": standalone,
            }):
                yield {"type": "token", "content": chunk}
        yield {
            "type": "done",
            "sources": [doc.metadata for doc in source_docs],
            "web_sources": web_results,
        }
    else:
        try:
            lectures = _relevant_lecture_titles(standalone, collection_names)
        except Exception:
            logging.exception("lecture title lookup failed")
            lectures = []
        yield {
            "type": "done",
            "sources": [doc.metadata for doc in source_docs],
            "lectures": lectures,
        }
