def mean_reciprocal_rank(rankings: list, relevant: list, k: int) -> float:
    """
    Returns the mean over customers of 1 / (position of the first relevant item in the top k), 0 if none.
    """
    total = 0.0
    n = len(rankings)

    for ranked, rel in zip(rankings, relevant):
        rel_set = set(rel)
        top_k = ranked[:k]
        for pos, item in enumerate(top_k, start=1):
            if item in rel_set:
                total += 1.0 / pos
                break

    return float(total / n)