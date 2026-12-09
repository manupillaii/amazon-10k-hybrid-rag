import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import pandas as pd


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation spacing for resilient matching."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def check_answer(ans: str, expected: Any, is_unanswerable: bool = False) -> bool:
    """Evaluate generated answer against expected list/string or abstention behavior."""
    norm_ans = normalize(ans)

    if is_unanswerable:
        abstain_markers = [
            "i don't know",
            "do not know",
            "not mentioned",
            "no mention",
            "not provided",
            "does not contain",
            "not contain",
            "cannot be determined",
            "not available",
            "not explicitly stated",
        ]
        return any(marker in norm_ans for marker in abstain_markers)

    if isinstance(expected, list):
        parts = [normalize(str(p)) for p in expected]
    else:
        parts = [normalize(p) for p in str(expected).split(",") if p.strip()]

    return all(part in norm_ans for part in parts)


def find_snippet_rank(docs: List[Any], snip: Optional[str]) -> Optional[int]:
    """Return 1-based rank of first chunk containing snip, or None if not found."""
    if not snip:
        return None
    norm_snip = normalize(snip)
    for idx, doc in enumerate(docs, start=1):
        content = getattr(doc, "page_content", str(doc))
        if norm_snip in normalize(content):
            return idx
    return None


def run_benchmark(
    test_set: List[Dict[str, Any]],
    modes: List[str],
    top_k: int,
    retrieve_fn: Callable[[str, str, int], List[Any]],
    generate_fn: Callable[[str, List[Any]], str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run benchmark across modes and return (summary_df, details_df)."""
    rows: List[Dict[str, Any]] = []
    total_items = len(test_set)

    for mode in modes:
        for idx, item in enumerate(test_set, start=1):
            q_num = item.get("q#", idx)
            question = item["q"]
            q_type = item.get("type", "answerable")
            is_unanswerable = q_type == "unanswerable"

            docs = retrieve_fn(question, mode, top_k)
            ans = generate_fn(question, docs)

            rank = None if is_unanswerable else find_snippet_rank(docs, item.get("snip"))
            hit = None if is_unanswerable else (rank is not None)
            ans_ok = check_answer(ans, item.get("ans", ""), is_unanswerable=is_unanswerable)

            rows.append(
                {
                    "mode": mode,
                    "top_k": top_k,
                    "q#": q_num,
                    "type": q_type,
                    "hit": hit,
                    "rank": float(rank) if rank is not None else float("nan"),
                    "ans_ok": ans_ok,
                    "question": question,
                    "ans_preview": ans[:160],
                }
            )
            print(f"[{mode} k={top_k}] {idx}/{total_items} done")

    details_df = pd.DataFrame(rows)
    summary_rows: List[Dict[str, Any]] = []

    for mode, grp in details_df.groupby("mode", sort=False):
        ans_grp = grp[grp["type"] != "unanswerable"]
        unans_grp = grp[grp["type"] == "unanswerable"]

        hit_rate = ans_grp["hit"].astype(bool).mean() if len(ans_grp) else float("nan")
        valid_ranks = ans_grp["rank"].dropna()
        mrr = (1.0 / valid_ranks).mean() if len(ans_grp) else float("nan")
        ans_acc = ans_grp["ans_ok"].astype(bool).mean() if len(ans_grp) else float("nan")
        abstain_rate = (
            unans_grp["ans_ok"].astype(bool).mean() if len(unans_grp) else float("nan")
        )

        summary_rows.append(
            {
                "mode": mode,
                "top_k": top_k,
                f"Hit@{top_k}": round(float(hit_rate), 3),
                f"MRR@{top_k}": round(float(mrr), 3),
                "Ans_Acc": round(float(ans_acc), 3),
                "Abstain_Rate": round(float(abstain_rate), 3),
            }
        )

    return pd.DataFrame(summary_rows), details_df
