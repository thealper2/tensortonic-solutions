def full_and_sampled_rank(scores: list, positive: int, negatives: list, seen: list, k: int) -> dict:
    """
    Returns {"full_rank", "sampled_rank", "full_hit", "sampled_hit"} for one held-out product.
    """
    s_pos = scores[positive]
    seen_set = set(seen)
    
    full_competitors = 0
    for j, score in enumerate(scores):
        if j == positive or j in seen_set:
            continue
        if score >= s_pos:
            full_competitors += 1
    full_rank = 1 + full_competitors
    
    sampled_competitors = 0
    for j in negatives:
        if scores[j] >= s_pos:
            sampled_competitors += 1
    sampled_rank = 1 + sampled_competitors
    
    return {
        "full_rank": int(full_rank),
        "sampled_rank": int(sampled_rank),
        "full_hit": bool(full_rank <= k),
        "sampled_hit": bool(sampled_rank <= k),
    }