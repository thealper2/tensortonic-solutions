import math


def ndcg_at_k(ranked: list, relevance: list, k: int) -> float:
    """
    Returns NDCG@k with gains 2^grade - 1, as a Python float between 0 and 1.
    """
    grade_map = {pid: g for pid, g in relevance}
    
    dcg = 0.0
    for pos, pid in enumerate(ranked[:k], start=1):
        g = grade_map.get(pid, 0)
        gain = (2 ** g) - 1
        dcg += gain / math.log2(pos + 1)
    
    ideal_grades = sorted((g for _, g in relevance), reverse=True)[:k]
    idcg = 0.0
    for pos, g in enumerate(ideal_grades, start=1):
        gain = (2 ** g) - 1
        idcg += gain / math.log2(pos + 1)
    
    if idcg == 0:
        return 0.0
    
    return float(dcg / idcg)