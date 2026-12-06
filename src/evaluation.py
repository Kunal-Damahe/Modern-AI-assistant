"""Retrieval evaluation metrics. No LLM calls: fast, free and repeatable."""


def first_hit_rank(retrieved_pages, expected_pages):
    """1-based rank of the first retrieved chunk from an expected page, or None."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected_pages:
            return rank
    return None


def summarize(results, min_relevance):
    """results: dicts with answerable, rank and best_relevance."""
    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]

    def share(items, condition):
        return sum(1 for r in items if condition(r)) / len(items) if items else 0.0

    return {
        "hit_rate": share(answerable, lambda r: r["rank"] is not None),
        "mrr": (
            sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable)
            if answerable
            else 0.0
        ),
        "false_reject_rate": share(answerable, lambda r: r["best_relevance"] < min_relevance),
        "correct_reject_rate": share(
            unanswerable, lambda r: r["best_relevance"] < min_relevance
        ),
    }
