import torch


def top_k_unseen(scores: torch.Tensor, seen_items: list[list[int]], k: int) -> list[list[int]]:
    """
    Returns each user's k highest-scoring items that are not in their seen list.
    """
    scores_list = scores.tolist()
    result = []
    for u in range(len(scores_list)):
        seen = set(seen_items[u])
        row = scores_list[u]
        candidates = [i for i in range(len(row)) if i not in seen]
        candidates.sort(key=lambda i: (-row[i], i))
        result.append(candidates[:k])
    return result