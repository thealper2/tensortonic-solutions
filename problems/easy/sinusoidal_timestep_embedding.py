import torch

def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float) -> torch.Tensor:
    """
    Returns the float32 sinusoidal embedding of shape (B, dim).
    """
    half = dim // 2
    i = torch.arange(half, dtype=torch.float32)
    freqs = torch.exp(-math.log(max_period) * i / half)

    t = timesteps.float()
    angles = t[:, None] * freqs[None, :]

    cos_part = torch.cos(angles)
    sin_part = torch.sin(angles)

    out = torch.cat([cos_part, sin_part], dim=1)

    if dim % 2 == 1:
        zeros = torch.zeros((out.shape[0], 1), dtype=torch.float32)
        out = torch.cat([out, zeros], dim=1)

    return out.to(torch.float32)