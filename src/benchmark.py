from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from retriever import retrieve_docs


def format_doc_label(doc: Any) -> str:
    """Format a document's source name and 1-based page number if present."""
    metadata = getattr(doc, "metadata", {}) or {}
    page = metadata.get("page")
    source_name = Path(str(metadata.get("source", "?"))).name
    if isinstance(page, int):
        return f"{source_name}, p.{page + 1}"
    return source_name


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation for lightweight matching."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_answer_text(raw_answer: Any) -> str:
    """Extract string content from strings or LangChain message objects."""
    if hasattr(raw_answer, "content"):
        content = raw_answer.content
        if isinstance(content, list):
            return " ".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in content
            ).strip()
        return str(content).strip()
    return str(raw_answer).strip()


def _default_answer_check(answer: str, expected_answer: Optional[str], answerable: bool) -> bool:
    """Default heuristic checker; pass a custom `answer_check_fn` for stricter grading."""
    norm_ans = normalize_text(answer)
    if not answerable:
        refusal_phrases = (
            "not mentioned",
            "does not mention",
            "not provided",
            "cannot be determined",
            "no information",
            "not found in the provided context",
            "insufficient information",
        )
        return any(phrase in norm_ans for phrase in refusal_phrases)

    if not expected_answer:
        return bool(norm_ans)

    expected_tokens = [tok for tok in normalize_text(expected_answer).split() if len(tok) > 2]
    if not expected_tokens:
        return normalize_text(expected_answer) in norm_ans
    overlap = sum(1 for tok in expected_tokens if tok in norm_ans) / len(expected_tokens)
    return overlap >= 0.5


def _find_snippet_rank(docs: Sequence[Any], snippet: Optional[str]) -> Optional[int]:
    """Return 1-based rank of the first retrieved doc containing `snippet`, or None."""
    if not snippet:
        return None
    norm_snip = normalize_text(snippet)
    if not norm_snip:
        return None
    for idx, doc in enumerate(docs, start=1):
        content = getattr(doc, "page_content", str(doc))
        if norm_snip in normalize_text(content):
            return idx
    return None


def _build_context(docs: Sequence[Any]) -> str:
    return "\n\n".join(
        f"[{format_doc_label(doc)}]\n{getattr(doc, 'page_content', str(doc))}"
        for doc in docs
    )


def run_benchmark(
    test_set: Sequence[Dict[str, Any]],
    modes: Sequence[str] = ("vector", "rewrite+rerank", "hybrid"),
    top_k: int = 8,
    vector_store: Any = None,
    bm25_retriever: Any = None,
    rerank_fn: Optional[Callable[[str, List[Any], int], Any]] = None,
    llm_invoke: Optional[Callable[[str], Any]] = None,
    answer_chain: Any = None,
    answer_check_fn: Optional[Callable[[str, Optional[str], bool], bool]] = None,
    retrieve_fn: Callable[..., Any] = retrieve_docs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run retrieval and optional generation across `modes` and `top_k`.

    Returns `(summary_df, details_df)`.
    Each item in `test_set` may include:
      - `q` (or `question`): query string
      - `ans` (or `expected_answer`): reference answer string
      - `snip` (or `snippet`): expected supporting text snippet
      - `answerable` (optional bool, defaults to True when `ans` is non-empty)
    """
    rows: List[Dict[str, Any]] = []
    checker = answer_check_fn or _default_answer_check

    for mode in modes:
        for idx, item in enumerate(test_set, start=1):
            question = item.get("q") or item.get("question") or ""
            expected_ans = item.get("ans") if "ans" in item else item.get("expected_answer")
            snippet = item.get("snip") if "snip" in item else item.get("snippet")
            answerable = item.get("answerable", bool(expected_ans and str(expected_ans).strip()))

            start_t = time.perf_counter()
            docs, search_query, scores = retrieve_fn(
                question,
                mode=mode,
                top_k=top_k,
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                rerank_fn=rerank_fn,
                llm_invoke=llm_invoke,
            )
            elapsed_s = time.perf_counter() - start_t

            snippet_rank = _find_snippet_rank(docs, snippet)
            snippet_hit = snippet_rank is not None
            mrr_at_k = (1.0 / snippet_rank) if snippet_rank is not None else 0.0

            answer_text = ""
            answer_correct: Optional[bool] = None
            if answer_chain is not None:
                context = _build_context(docs)
                if hasattr(answer_chain, "invoke"):
                    raw_ans = answer_chain.invoke({"context": context, "question": question})
                elif callable(answer_chain):
                    raw_ans = answer_chain(context, question)
                else:
                    raise TypeError("answer_chain must have .invoke() or be callable.")
                answer_text = _extract_answer_text(raw_ans)
                answer_correct = checker(answer_text, expected_ans, bool(answerable))

            top_score = next((s for s in scores if s is not None), None)

            rows.append(
                {
                    "mode": mode,
                    "top_k": top_k,
                    "qid": item.get("id", idx),
                    "question": question,
                    "search_query": search_query,
                    "answerable": bool(answerable),
                    "num_docs": len(docs),
                    "top_score": top_score,
                    "snippet_hit": snippet_hit,
                    "snippet_rank": snippet_rank,
                    "mrr": mrr_at_k,
                    "answer_correct": answer_correct,
                    "latency_s": round(elapsed_s, 4),
                    "answer": answer_text,
                    "expected_answer": expected_ans,
                }
            )

    details_df = pd.DataFrame(rows)
    if details_df.empty:
        summary_df = pd.DataFrame(
            columns=[
                "mode",
                "top_k",
                "questions",
                "snippet_hit_rate",
                "mrr",
                "answer_accuracy",
                "avg_latency_s",
            ]
        )
        return summary_df, details_df

    grouped = details_df.groupby(["mode", "top_k"], sort=False)
    summary_rows: List[Dict[str, Any]] = []
    for (mode_val, k_val), grp in grouped:
        acc_series = grp["answer_correct"].dropna()
        summary_rows.append(
            {
                "mode": mode_val,
                "top_k": k_val,
                "questions": len(grp),
                "snippet_hit_rate": round(float(grp["snippet_hit"].mean()), 4),
                "mrr": round(float(grp["mrr"].mean()), 4),
                "answer_accuracy": round(float(acc_series.mean()), 4) if not acc_series.empty else None,
                "avg_latency_s": round(float(grp["latency_s"].mean()), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, details_df
