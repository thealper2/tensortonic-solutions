import torch


def router_losses(logits: torch.Tensor, k: int) -> dict:
    """
    Returns {"balance": float, "z": float}.
    """
    x = logits.to(torch.float32)
    T, E = x.shape

    chosen = torch.topk(x, k, dim=-1).indices
    counts = torch.bincount(chosen.reshape(-1), minlength=E).to(torch.float32)
    f = counts / (T * k)

    probs = torch.softmax(x, dim=-1)
    P = probs.mean(dim=0)

    balance = E * torch.sum(f * P)

    lse = torch.logsumexp(x, dim=-1)
    z = torch.mean(lse * lse)

    return {
        "balance": float(balance.item()),
        "z": float(z.item()),
    }