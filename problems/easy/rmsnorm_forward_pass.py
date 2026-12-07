import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    dtype = x.dtype
    xf = x.to(torch.float32)
    gf = g.to(torch.float32)

    ms = xf.pow(2).mean(dim=-1, keepdim=True)
    rms = torch.rsqrt(ms + epsilon)

    out = xf * rms * gf
    return out.to(dtype)
