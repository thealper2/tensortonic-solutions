import math


def coverage_and_head_share(recommendations: list, popularity: list) -> dict:
    """
    Returns {"coverage", "head_share"} as Python floats.
    """
    n = len(popularity)
    head_count = math.ceil(n / 10)
    
    order = sorted(range(n), key=lambda i: (-popularity[i], i))
    head_set = set(order[:head_count])
    
    all_slots = []
    for rec in recommendations:
        all_slots.extend(rec)
    
    distinct = set(all_slots)
    coverage = len(distinct) / n
    
    if not all_slots:
        head_share = 0.0
    else:
        head_slots = sum(1 for item in all_slots if item in head_set)
        head_share = head_slots / len(all_slots)
    
    return {
        "coverage": float(coverage),
        "head_share": float(head_share),
    }