from typing import Any, Callable, Dict, List, Optional


def rewrite_query(query: str, llm_invoke: Callable[[str], str]) -> str:
    """Rewrite a user query into a more search-friendly query for 10-K retrieval."""
    prompt = (
        "Rewrite the user's question as a clear, specific search query for finding the answer "
        "in a long document. Expand abbreviations, add the key terms a formal document would use, "
        "and keep it to one sentence. Return ONLY the query.\n\n"
        f"Question: {query}"
    )
    rewritten = llm_invoke(prompt).strip()
    return rewritten or query


def retrieve_vector(
    query: str,
    vector_store: Any,
    top_k: int = 10,
) -> List[Any]:
    """Retrieve top_k documents using dense vector similarity."""
    if hasattr(vector_store, "similarity_search"):
        return vector_store.similarity_search(query, k=top_k)
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    return retriever.invoke(query)


def retrieve_hybrid(
    query: str,
    vector_store: Any,
    bm25_retriever: Any,
    rerank_fn: Optional[Callable[[str, List[Any], int], List[Any]]] = None,
    candidate_k: int = 20,
    top_k: int = 10,
    use_rewrite: bool = True,
    llm_invoke: Optional[Callable[[str], str]] = None,
) -> List[Any]:
    """Retrieve candidates via dense + BM25, optionally rewrite query, and rerank."""
    search_query = query
    if use_rewrite and llm_invoke is not None:
        search_query = rewrite_query(query, llm_invoke)

    dense_docs = retrieve_vector(search_query, vector_store, top_k=candidate_k)

    if hasattr(bm25_retriever, "invoke"):
        bm25_docs = bm25_retriever.invoke(search_query)
    else:
        bm25_docs = bm25_retriever.get_relevant_documents(search_query)

    # Deduplicate while preserving candidate order
    seen = set()
    merged: List[Any] = []
    for doc in dense_docs + list(bm25_docs):
        key = getattr(doc, "page_content", str(doc))
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    if rerank_fn is not None:
        return rerank_fn(query, merged, top_k)
    return merged[:top_k]


def retrieve_docs(
    query: str,
    mode: str = "hybrid",
    top_k: int = 10,
    vector_store: Any = None,
    bm25_retriever: Any = None,
    rerank_fn: Optional[Callable[[str, List[Any], int], Tuple[List[Any], List[Optional[float]]]]] = None,
    llm_invoke: Optional[Callable[[str], str]] = None,
) -> Tuple[List[Any], str, List[Optional[float]]]:
    """Return (docs, search_query, scores) for 'vector', 'rewrite+rerank', and 'hybrid'."""
    search_query = query

    if mode == "vector":
        docs = retrieve_vector(query, vector_store=vector_store, top_k=top_k)
        scores: List[Optional[float]] = [None] * len(docs)
        return docs, search_query, scores

    if mode == "rewrite+rerank":
        if llm_invoke is not None:
            search_query = rewrite_query(query, llm_invoke)
        candidates = retrieve_vector(
            search_query, vector_store=vector_store, top_k=max(top_k * 2, 16)
        )
        if rerank_fn is not None:
            docs, scores = rerank_fn(query, candidates, top_k)
            return docs, search_query, scores
        docs = candidates[:top_k]
        return docs, search_query, [None] * len(docs)

    if mode == "hybrid":
        if bm25_retriever is None:
            raise ValueError("bm25_retriever is required for mode='hybrid'")
        docs, search_query, scores = retrieve_hybrid(
            query=query,
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
            rerank_fn=rerank_fn,
            top_k=top_k,
            use_rewrite=True,
            llm_invoke=llm_invoke,
        )
        return docs, search_query, scores

    raise ValueError(f"Unsupported retrieval mode: {mode}")
