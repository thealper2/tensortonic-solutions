import torch


def top_k_gating(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (gates, indices), both of shape (T, k).
    """
    x = logits.to(torch.float32)
    top_logits, indices = torch.topk(x, k, dim=-1)
    gates = torch.softmax(top_logits, dim=-1)
    return gates.to(torch.float32), indices.to(torch.int64)