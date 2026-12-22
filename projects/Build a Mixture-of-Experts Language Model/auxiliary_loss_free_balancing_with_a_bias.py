import torch


def route_with_bias(scores: torch.Tensor, bias: torch.Tensor, k: int, rate: float) -> dict:
    """
    Returns {"indices": int64 (T, k), "gates": float32 (T, k), "new_bias": float32 (E,)}.
    """
    s = scores.to(torch.float32)
    b = bias.to(torch.float32)
    T, E = s.shape

    biased = s + b.unsqueeze(0)
    indices = torch.topk(biased, k, dim=-1).indices.to(torch.int64)

    chosen_scores = s.gather(-1, indices)
    gates = chosen_scores / chosen_scores.sum(dim=-1, keepdim=True)

    counts = torch.bincount(indices.reshape(-1), minlength=E).to(torch.float32)
    c_bar = (T * k) / E
    diff = c_bar - counts
    sign = torch.sign(diff)
    new_bias = (b + rate * sign).to(torch.float32)

    return {
        "indices": indices,
        "gates": gates.to(torch.float32),
        "new_bias": new_bias,
    }