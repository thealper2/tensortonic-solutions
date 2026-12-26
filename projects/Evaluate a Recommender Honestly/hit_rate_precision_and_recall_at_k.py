def hit_precision_recall(ranked: list, relevant: list, k: int) -> dict:
    """
    Returns {"hit", "precision", "recall"} for the first k recommendations, as Python floats.
    """
    top_k = ranked[:k]
    relevant_set = set(relevant)
    hits = sum(1 for item in top_k if item in relevant_set)

    hit = 1.0 if hits > 0 else 0.0
    precision = hits / k
    recall = hits / len(relevant)

    return {
        "hit": float(hit),
        "precision": float(precision),
        "recall": float(recall),
    }