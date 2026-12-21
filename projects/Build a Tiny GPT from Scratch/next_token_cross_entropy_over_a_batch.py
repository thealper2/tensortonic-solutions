import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    logits = logits.to(torch.float32)
    targets = targets.to(torch.int64)

    B, T, V = logits.shape
    flat_logits = logits.reshape(B * T, V)
    flat_targets = targets.reshape(B * T)

    mask = flat_targets != -1
    valid_logits = flat_logits[mask]
    valid_targets = flat_targets[mask]

    log_probs = torch.log_softmax(valid_logits, dim=-1)
    target_log_probs = log_probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)

    loss = -target_log_probs.mean()
    return float(loss.item())