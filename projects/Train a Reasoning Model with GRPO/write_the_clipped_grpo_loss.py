import torch


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor, clip_eps: float, beta: float) -> torch.Tensor:
    """
    Returns the clipped GRPO loss with a KL penalty, as a 0-dimensional tensor.
    """
    lp = logp.to(torch.float32)
    old_lp = old_logp.to(torch.float32)
    ref_lp = ref_logp.to(torch.float32)
    adv = advantages.to(torch.float32)
    m = mask.to(torch.float32)

    ratio = torch.exp(lp - old_lp)

    unclipped = ratio * adv.unsqueeze(1)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv.unsqueeze(1)
    surrogate = torch.minimum(unclipped, clipped)

    d = ref_lp - lp
    k3 = torch.exp(d) - d - 1.0

    token_loss = -(surrogate - beta * k3)

    masked_loss = token_loss * m
    per_answer = masked_loss.sum(dim=1) / m.sum(dim=1)

    loss = per_answer.mean()
    return loss