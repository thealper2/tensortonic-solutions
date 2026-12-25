import torch


def aggregate_token_loss(token_loss: torch.Tensor, mask: torch.Tensor, mode: str, max_tokens: int) -> torch.Tensor:
    """
    Returns the batch loss for one of three ways of normalizing by length.
    """
    tl = token_loss.to(torch.float32)
    m = mask.to(torch.float32)

    masked = tl * m

    if mode == "sequence":
        per_answer = masked.sum(dim=1) / m.sum(dim=1)
        return per_answer.mean().to(torch.float32)
    elif mode == "token":
        total = masked.sum()
        count = m.sum()
        return (total / count).to(torch.float32)
    elif mode == "constant":
        B = tl.shape[0]
        total = masked.sum()
        return (total / (B * max_tokens)).to(torch.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")