import torch


def kl_and_clip_fraction(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, clip_eps: float) -> dict:
    """
    Returns {"approx_kl": float, "clip_fraction": float}.
    """
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    approx_kl = ((ratio - 1.0) - log_ratio).mean()
    clipped = (ratio - 1.0).abs() > clip_eps
    clip_fraction = clipped.float().mean()

    return {
        "approx_kl": float(approx_kl.item()),
        "clip_fraction": float(clip_fraction.item()),
    }