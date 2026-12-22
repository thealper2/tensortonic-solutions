import math
import torch


def online_softmax(scores: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """
    Returns the running max and running sum after each chunk, one row per chunk.
    """
    m = float('-inf')
    l = 0.0
    rows = []

    n = len(scores)
    for start in range(0, n, chunk_size):
        chunk = scores[start:start + chunk_size]
        chunk_max = max(float(v) for v in chunk)
        m_new = max(m, chunk_max)
        l = l * math.exp(m - m_new) + sum(math.exp(float(v) - m_new) for v in chunk)
        m = m_new
        rows.append([m, l])

    return torch.tensor(rows, dtype=torch.float64)