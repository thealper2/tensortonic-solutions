import torch
import torch.nn.functional as F


def recall_at_k(similarity: torch.Tensor, targets: list[int], k: int) -> float:
    """
    Returns the fraction of pictures whose correct caption is among the top k.
    """
    N = similarity.shape[0]
    rows = torch.arange(N, device=similarity.device)
    target_scores = similarity[rows, targets].unsqueeze(1)
    higher_count = (similarity > target_scores).sum(dim=1)
    found = (higher_count < k).float()
    return float(found.mean().item())