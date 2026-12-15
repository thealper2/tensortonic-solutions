import math
import torch
import torch.nn.functional as F


def parameter_matched_swiglu(
    x: torch.Tensor, w_g: torch.Tensor, w_v: torch.Tensor,
    w_o: torch.Tensor, base_params: int,
) -> dict:
    """
    Returns output, hidden_width, and parameter_count in a dictionary.
    """
    dtype = x.dtype
    device = x.device

    xf = x.to(torch.float32)
    d = xf.shape[-1]
    H = w_g.shape[1]
    
    h = min(H, max(1, math.floor(base_params / (3 * d) + 0.5)))

    wg = w_g.to(torch.float32)[:, :h]
    wv = w_v.to(torch.float32)[:, :h]
    wo = w_o.to(torch.float32)[:h, :]

    gate = F.silu(xf @ wg)
    value = xf @ wv
    out = (gate * value) @ wo

    return {
        "output": out.to(dtype),
        "hidden_width": int(h),
        "parameter_count": int(3 * d * h),
    }