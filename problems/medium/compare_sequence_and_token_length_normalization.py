import torch

def grpo_length_normalization_audit(
    token_log_probs: torch.Tensor, advantages: torch.Tensor, token_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: sequence_summed and token_averaged (tensors), magnitude_ratio (scalar tensor).
    """
    dtype = token_log_probs.dtype
    device = token_log_probs.device

    lp = token_log_probs
    A = advantages.to(dtype=dtype, device=device)
    mask = token_mask.to(device=device, dtype=torch.bool)

    masked_lp = torch.where(mask, lp, torch.zeros_like(lp))
    summed_logp = masked_lp.sum(dim=1)

    sequence_summed = A * summed_logp

    counts = mask.sum(dim=1).to(dtype=dtype)
    safe_counts = torch.where(counts > 0, counts, torch.ones_like(counts))
    token_averaged = torch.where(counts > 0, sequence_summed / safe_counts, torch.zeros_like(sequence_summed))

    num = sequence_summed.abs().sum()
    den = token_averaged.abs().sum()
    if den == 0:
        magnitude_ratio = torch.zeros((), dtype=dtype, device=device)
    else:
        magnitude_ratio = num / den

    return {
        "sequence_summed": sequence_summed.to(dtype),
        "token_averaged": token_averaged.to(dtype),
        "magnitude_ratio": magnitude_ratio.to(dtype),
    }
