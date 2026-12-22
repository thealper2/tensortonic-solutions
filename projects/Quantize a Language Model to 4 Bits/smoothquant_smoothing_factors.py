import torch


def smooth_scales(act_absmax: torch.Tensor, weight: torch.Tensor, alpha: float) -> dict:
    """
    Returns SmoothQuant's per-channel scales, the smoothed weight and the smoothed activation maxima.
    """
    act = act_absmax.to(torch.float64)
    w = weight.to(torch.float64)

    x_max = act.clamp(min=1e-5)
    w_max = w.abs().amax(dim=0).clamp(min=1e-5)

    scales = (x_max ** alpha) / (w_max ** (1.0 - alpha))

    smoothed_weight = w * scales.unsqueeze(0)
    smoothed_act_absmax = act / scales

    return {
        "scales": scales,
        "smoothed_weight": smoothed_weight,
        "smoothed_act_absmax": smoothed_act_absmax,
    }