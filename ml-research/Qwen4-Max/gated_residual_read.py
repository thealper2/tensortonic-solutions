import torch
import torch.nn.functional as F


def gated_residual_read(branches: torch.Tensor, norm_weight: torch.Tensor, down_weight: torch.Tensor, up_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns a tuple of the sublayer input shaped (batch, seq_len, d) and the read gates shaped (batch, seq_len, branches, d).
    """
    dtype = branches.dtype
    device = branches.device
    B, T, nr, d = branches.shape
    eps = 1e-6

    mean_sq = branches.pow(2).mean(dim=-1, keepdim=True)
    rms = torch.rsqrt(mean_sq + eps)
    normed = branches * rms * (1.0 + norm_weight)

    vec = normed.reshape(B, T, nr * d)

    down = down_weight.to(dtype)
    up = up_weight.to(dtype)

    z = vec @ down.T
    z = z / float(nr)
    z = F.silu(z)
    g = torch.sigmoid(z @ up.T)
    G = g.reshape(B, T, nr, d)

    x = (G * normed).mean(dim=2)

    return x, G