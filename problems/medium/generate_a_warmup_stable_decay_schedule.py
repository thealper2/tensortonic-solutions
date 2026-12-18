import torch

def wsd_learning_rate(
    total_steps: int, warmup_steps: int, stable_steps: int,
    peak_learning_rate: int | float, final_ratio: int | float,
) -> torch.Tensor:
    """
    Returns a CPU float64 tensor of shape (total_steps,).
    """
    w = warmup_steps
    s = stable_steps
    d = total_steps - w - s

    parts = []

    if w > 0:
        t = torch.arange(0, w, dtype=torch.float64)
        warmup = peak_learning_rate * (t + 1) / w
        parts.append(warmup)

    if s > 0:
        stable = torch.full((s,), peak_learning_rate, dtype=torch.float64)
        parts.append(stable)

    j = torch.arange(0, d, dtype=torch.float64)
    if d == 1:
        p = torch.ones(1, dtype=torch.float64)
    else:
        p = j / (d - 1)

    decay = peak_learning_rate * (final_ratio + (1.0 - final_ratio) * (1.0 + torch.cos(torch.pi * p)) / 2.0)
    parts.append(decay)

    return torch.cat(parts, dim=0).to(torch.float64)
