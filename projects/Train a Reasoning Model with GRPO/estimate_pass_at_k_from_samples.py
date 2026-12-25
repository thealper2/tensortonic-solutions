import math


def pass_at_k(num_samples: list[int], num_correct: list[int], k: int) -> float:
    """
    Returns the unbiased pass at k averaged over problems.
    """
    total = 0.0
    count = 0
    for n, c in zip(num_samples, num_correct):
        denom = math.comb(n, k)
        num = math.comb(n - c, k)
        pass_k = 1.0 - num / denom
        total += pass_k
        count += 1
    return float(total / count)