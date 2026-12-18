import torch

def clipped_grpo_surrogate(
    new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
    advantages: torch.Tensor, token_mask: torch.Tensor,
    clip_epsilon: int | float = 0.2,
) -> dict:
    """
    Returns a dict: loss and clipped_fraction (scalars), per_sequence_surrogate (tensor).
    """
    log_diff = new_log_probs - old_log_probs
    log_diff = torch.clamp(log_diff, -60.0, 60.0)
    r = torch.exp(log_diff)

    A = advantages.unsqueeze(1)

    surrogate_unclipped = r * A
    surrogate_clipped = torch.clamp(r, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * A
    s = torch.minimum(surrogate_unclipped, surrogate_clipped)

    mask_f = token_mask.to(s.dtype)
    s_masked = s * mask_f

    seq_counts = token_mask.sum(dim=1).to(s.dtype)
    seq_sums = s_masked.sum(dim=1)
    per_sequence = torch.where(
        seq_counts > 0,
        seq_sums / torch.clamp(seq_counts, min=1.0),
        torch.zeros_like(seq_sums),
    )

    total_selected = token_mask.sum()
    if total_selected.item() == 0:
        loss = torch.zeros((), dtype=s.dtype, device=s.device)
        clipped_fraction = torch.zeros((), dtype=s.dtype, device=s.device)
    else:
        loss = -s_masked.sum() / total_selected.to(s.dtype)
        outside = (r < (1.0 - clip_epsilon)) | (r > (1.0 + clip_epsilon))
        clipped_count = (outside & token_mask).sum().to(s.dtype)
        clipped_fraction = clipped_count / total_selected.to(s.dtype)

    return {
        "loss": loss,
        "per_sequence_surrogate": per_sequence,
        "clipped_fraction": clipped_fraction,
    }