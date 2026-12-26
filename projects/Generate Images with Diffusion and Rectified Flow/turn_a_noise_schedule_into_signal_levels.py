import math
import torch


def alpha_bar_schedule(kind: str, num_steps: int) -> torch.Tensor:
    """
    Returns a (T,) float32 tensor: entry t is alpha bar t, the fraction of signal left after steps 0 to t.
    """
    T = num_steps

    if kind == "linear":
        betas = torch.linspace(0.0001, 0.02, T, dtype=torch.float64)
    elif kind == "cosine":
        s = 0.008
        u = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((u / T + s) / (1.0 + s)) * (math.pi / 2.0)) ** 2
        betas = torch.clamp(1.0 - f[1:] / f[:-1], max=0.999)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    return alpha_bar.to(torch.float32)