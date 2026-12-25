import torch
import torch.nn.functional as F


def token_kl(policy_logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the average per-token KL divergence from the reference to the policy.
    """
    p_logits = policy_logits.to(torch.float32)
    q_logits = ref_logits.to(torch.float32)
    m = mask.to(torch.float32)

    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = torch.exp(log_p)

    kl = (p * (log_p - log_q)).sum(dim=-1)

    mask_sum = m.sum()
    if mask_sum.item() == 0:
        return (kl * 0.0).sum().to(torch.float32)

    weighted = (kl * m).sum() / mask_sum
    return weighted.to(torch.float32)