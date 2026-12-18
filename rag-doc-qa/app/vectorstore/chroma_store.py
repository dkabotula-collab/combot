# ChromaDB operations — no parsing or LLM logic here

import os

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever

load_dotenv()

_CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
# Legacy suffix from the removed CLIP image index. Kept so list/delete can
# ignore or clean up leftover collections from older deployments.
_LEGACY_IMAGE_SUFFIX = "__clip_images"

_embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path=_CHROMA_DB_PATH)


def get_or_create_collection(collection_name: str) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=_embeddings,
        persist_directory=_CHROMA_DB_PATH,
    )


# BM25 has no persistent index of its own — it's rebuilt in memory from the
# same chunks already stored in Chroma, then cached per collection so we
# don't re-scan/re-tokenize the whole corpus on every query.
_bm25_cache: dict[str, BM25Retriever] = {}


def invalidate_bm25_cache(collection_name: str) -> None:
    """Drop the cached BM25 index for a collection so it's rebuilt from the
    latest chunks on next retrieval. Call this after ingesting new documents
    into a collection that may have already been queried."""
    _bm25_cache.pop(collection_name, None)


def _get_bm25_retriever(collection_name: str) -> BM25Retriever | None:
    if collection_name in _bm25_cache:
        return _bm25_cache[collection_name]

    col = client.get_or_create_collection(collection_name)
    stored = col.get(include=["documents", "metadatas"])
    texts = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    if not texts:
        return None

    docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(texts, metadatas)]
    retriever = BM25Retriever.from_documents(docs)
    _bm25_cache[collection_name] = retriever
    return retriever


def get_retriever(
    collection_name: str, k: int = 5, bm25_weight: float = 0.5
) -> VectorStoreRetriever | BaseRetriever:
    """Hybrid retriever: dense (embedding) similarity + BM25 keyword search,
    merged via reciprocal rank fusion. Dense search alone can miss exact
    terms (drug names, acronyms like "DPP-4") that keyword matching catches
    directly, and vice versa for paraphrased/semantic queries.
    """
    dense = get_or_create_collection(collection_name).as_retriever(search_kwargs={"k": k})

    bm25 = _get_bm25_retriever(collection_name)
    if bm25 is None:
        # Nothing indexed yet — dense retriever alone will just return no
        # results, which is correct.
        return dense

    bm25.k = k
    return EnsembleRetriever(retrievers=[dense, bm25], weights=[1 - bm25_weight, bm25_weight])


def get_multi_retriever(collection_names: list[str], k: int = 5):
    """Query each collection independently and return the combined documents.

    get_retriever() returns the reciprocal-rank-fused union of dense + BM25
    hits, which isn't capped at k on its own — slice to k here so callers'
    "k results per collection" contract (and downstream context/prompt size)
    doesn't silently grow just because hybrid search was added.
    """
    def retrieve(question: str) -> list[Document]:
        docs: list[Document] = []
        for name in collection_names:
            docs.extend(get_retriever(name, k).invoke(question)[:k])
        return docs

    return retrieve


def rank_collections(
    question: str,
    collection_names: list[str],
    max_results: int = 3,
    margin: float = 0.15,
    max_distance: float = 0.62,
) -> list[str]:
    """Collections whose best chunk is closest to the question, most relevant first.

    Dense-embedding distance (lower = closer). Keeps only collections within
    `margin` of the best one and under `max_distance` so unrelated lectures
    that merely returned their "top 5" chunks are not listed.
    """
    scored: list[tuple[float, str]] = []
    for name in collection_names:
        try:
            hits = get_or_create_collection(name).similarity_search_with_score(question, k=3)
        except Exception:
            continue
        if hits:
            scored.append((min(score for _, score in hits), name))
    scored.sort()
    if not scored or scored[0][0] > max_distance:
        return []
    best = scored[0][0]
    return [name for dist, name in scored if dist <= best + margin and dist <= max_distance][
        :max_results
    ]


_title_slide_cache: dict[str, tuple[str, str]] = {}


def get_title_slide(collection_name: str) -> tuple[str, str]:
    """(title metadata, text) of the first slide/page of a collection, or ("", "")."""
    if collection_name in _title_slide_cache:
        return _title_slide_cache[collection_name]

    col = client.get_or_create_collection(collection_name)
    result = ("", "")
    for where in ({"slide": 1}, {"page": 1}, {"source_page": 1}):
        try:
            stored = col.get(where=where, include=["documents", "metadatas"], limit=5)
        except Exception:
            continue
        docs, metas = stored.get("documents") or [], stored.get("metadatas") or []
        if docs:
            meta_title = next(
                ((m or {}).get("title") or (m or {}).get("slide_title") or "" for m in metas), ""
            )
            result = (meta_title or "", docs[0] or "")
            break
    _title_slide_cache[collection_name] = result
    return result


def collection_has_documents(collection_name: str) -> bool:
    col = client.get_or_create_collection(collection_name)
    return col.count() > 0


def list_collections() -> list[str]:
    return [
        col.name for col in client.list_collections()
        if not col.name.endswith(_LEGACY_IMAGE_SUFFIX)
    ]


def delete_collection(collection_name: str) -> None:
    """Delete a text collection and any leftover legacy CLIP image index."""
    invalidate_bm25_cache(collection_name)
    _title_slide_cache.pop(collection_name, None)
    client.delete_collection(collection_name)
    legacy_image = f"{collection_name}{_LEGACY_IMAGE_SUFFIX}"
    try:
        client.delete_collection(legacy_image)
    except Exception:
        pass
