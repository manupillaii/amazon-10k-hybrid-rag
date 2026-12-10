from __future__ import annotations

import re
from typing import Any, Callable, List, Optional, Tuple


DEFAULT_REWRITE_PROMPT = (
    "Rewrite the user's question into a concise, keyword-rich search query for an "
    "SEC 10-K filing. Return only the rewritten query with no explanation.\n\n"
    "Question: {query}\n"
    "Search query:"
)


def _extract_text(llm_output: Any) -> str:
    """Normalize string or LangChain AIMessage outputs to a stripped string."""
    if hasattr(llm_output, "content"):
        content = llm_output.content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return " ".join(parts).strip()
        return str(content).strip()
    return str(llm_output).strip()


def rewrite_query(
    query: str,
    llm_invoke: Optional[Callable[[str], Any]] = None,
    prompt_template: str = DEFAULT_REWRITE_PROMPT,
) -> str:
    """Rewrite a question into a search query using `llm_invoke`, falling back to `query`."""
    if llm_invoke is None or not query.strip():
        return query
    prompt = prompt_template.format(query=query)
    rewritten = _extract_text(llm_invoke(prompt))
    return rewritten if rewritten else query


def _docs_from_bm25(bm25_retriever: Any, query: str, top_k: int) -> List[Any]:
    """Support LangChain retrievers, `.invoke()`, or BM25Okapi-style objects."""
    if hasattr(bm25_retriever, "invoke"):
        return list(bm25_retriever.invoke(query))[:top_k]
    if hasattr(bm25_retriever, "get_relevant_documents"):
        return list(bm25_retriever.get_relevant_documents(query))[:top_k]
    if hasattr(bm25_retriever, "get_top_n") and hasattr(bm25_retriever, "documents"):
        tokens = re.findall(r"\w+", query.lower())
        return list(bm25_retriever.get_top_n(tokens, bm25_retriever.documents, n=top_k))
    raise TypeError(
        "Unsupported bm25_retriever object. Expected a retriever with .invoke() "
        "or a BM25Okapi instance with .documents and .get_top_n()."
    )


def retrieve_vector(
    query: str,
    vector_store: Any,
    top_k: int = 10,
    return_scores: bool = False,
) -> Tuple[List[Any], List[Optional[float]]]:
    """Retrieve documents from a LangChain vector store (e.g., Chroma)."""
    if vector_store is None:
        raise ValueError("vector_store is required for retrieval.")

    if return_scores and hasattr(vector_store, "similarity_search_with_score"):
        pairs = vector_store.similarity_search_with_score(query, k=top_k)
        docs = [doc for doc, _ in pairs]
        scores: List[Optional[float]] = [float(score) for _, score in pairs]
        return docs, scores

    if hasattr(vector_store, "similarity_search"):
        docs = list(vector_store.similarity_search(query, k=top_k))
    elif hasattr(vector_store, "invoke"):
        docs = list(vector_store.invoke(query))[:top_k]
    else:
        raise TypeError("Unsupported vector_store object.")

    return docs, [None] * len(docs)


def _apply_reranker(
    query: str,
    candidates: List[Any],
    top_k: int,
    rerank_fn: Optional[Callable[[str, List[Any], int], Any]] = None,
) -> Tuple[List[Any], List[Optional[float]]]:
    """Rerank candidates using a custom `rerank_fn` or a `CrossEncoder`-like object."""
    if not candidates:
        return [], []

    if rerank_fn is not None:
        result = rerank_fn(query, candidates, top_k)
        if isinstance(result, tuple) and len(result) == 2:
            docs, scores = result
            return list(docs)[:top_k], list(scores)[:top_k]
        if isinstance(result, list) and result and isinstance(result[0], tuple) and len(result[0]) == 2:
            ranked = sorted(result, key=lambda pair: pair[1], reverse=True)[:top_k]
            return [doc for doc, _ in ranked], [float(score) for _, score in ranked]
        docs = list(result)[:top_k]
        return docs, [None] * len(docs)

    return candidates[:top_k], [None] * min(len(candidates), top_k)


def retrieve_hybrid(
    query: str,
    vector_store: Any,
    bm25_retriever: Any,
    top_k: int = 10,
    rerank_fn: Optional[Callable[[str, List[Any], int], Any]] = None,
    use_rewrite: bool = True,
    llm_invoke: Optional[Callable[[str], Any]] = None,
    candidate_k: Optional[int] = None,
) -> Tuple[List[Any], str, List[Optional[float]]]:
    """Combine dense vector and lexical BM25 candidates, deduplicate, and optionally rerank."""
    if bm25_retriever is None:
        raise ValueError("bm25_retriever is required for mode='hybrid'.")

    search_query = rewrite_query(query, llm_invoke) if use_rewrite else query
    pool_k = candidate_k if candidate_k is not None else max(top_k * 2, 16)

    vec_docs, _ = retrieve_vector(search_query, vector_store=vector_store, top_k=pool_k)
    bm25_docs = _docs_from_bm25(bm25_retriever, search_query, top_k=pool_k)

    merged: List[Any] = []
    seen_keys = set()
    for doc in vec_docs + bm25_docs:
        meta = getattr(doc, "metadata", {}) or {}
        key = (
            getattr(doc, "page_content", str(doc)),
            meta.get("source"),
            meta.get("page"),
            meta.get("chunk_id"),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(doc)

    docs, scores = _apply_reranker(
        query=query,
        candidates=merged,
        top_k=top_k,
        rerank_fn=rerank_fn,
    )
    return docs, search_query, scores


def retrieve_docs(
    query: str,
    mode: str = "hybrid",
    top_k: int = 10,
    vector_store: Any = None,
    bm25_retriever: Any = None,
    rerank_fn: Optional[Callable[[str, List[Any], int], Any]] = None,
    llm_invoke: Optional[Callable[[str], Any]] = None,
    use_rewrite: bool = True,
) -> Tuple[List[Any], str, List[Optional[float]]]:
    """Dispatch retrieval across 'vector', 'rewrite+rerank', and 'hybrid'.

    Always returns `(docs, search_query, scores)`.
    """
    if mode == "vector":
        docs, scores = retrieve_vector(query, vector_store=vector_store, top_k=top_k)
        return docs, query, scores

    if mode == "rewrite+rerank":
        search_query = rewrite_query(query, llm_invoke) if use_rewrite else query
        candidates, _ = retrieve_vector(
            search_query,
            vector_store=vector_store,
            top_k=max(top_k * 2, 16),
        )
        docs, scores = _apply_reranker(
            query=query,
            candidates=candidates,
            top_k=top_k,
            rerank_fn=rerank_fn,
        )
        return docs, search_query, scores

    if mode == "hybrid":
        return retrieve_hybrid(
            query=query,
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
            top_k=top_k,
            rerank_fn=rerank_fn,
            use_rewrite=use_rewrite,
            llm_invoke=llm_invoke,
        )

    raise ValueError(f"Unsupported retrieval mode: {mode!r}")
