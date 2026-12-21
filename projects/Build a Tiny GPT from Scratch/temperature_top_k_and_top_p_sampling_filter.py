import torch


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """
    Returns next-token probabilities after temperature, top-k and top-p, renormalized to sum to 1.
    """
    x = logits.to(torch.float32)

    x = x / float(temperature)

    V = x.shape[-1]
    if top_k > 0 and top_k < V:
        kth_values = x.topk(top_k, dim=-1).values[..., -1:]
        x = torch.where(x >= kth_values, x, torch.full_like(x, float('-inf')))

    probs = torch.softmax(x, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True, stable=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        above = cumsum - sorted_probs
        keep_sorted = above < top_p
        keep_sorted[..., 0] = True

        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep.scatter_(-1, sorted_indices, keep_sorted)

        probs = torch.where(keep, probs, torch.zeros_like(probs))

    total = probs.sum(dim=-1, keepdim=True)
    probs = probs / total

    return probs.to(torch.float32)