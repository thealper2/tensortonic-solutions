from typing import Callable

import torch


def ddpm_loss(denoiser: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
              x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alpha_bars: torch.Tensor) -> torch.Tensor:
    """
    Returns a 0-dimensional float32 tensor: the mean squared error between the predicted and the true noise.
    """
    x0 = x0.to(torch.float32)
    noise = noise.to(torch.float32)
    ab = alpha_bars.to(torch.float32)
    t = t.to(torch.long)

    T = ab.shape[0]
    B = x0.shape[0]

    ab_sel = ab[t]
    view_shape = [B] + [1] * (x0.dim() - 1)
    ab_view = ab_sel.view(*view_shape)

    x_t = torch.sqrt(ab_view) * x0 + torch.sqrt(1.0 - ab_view) * noise
    time_frac = t.to(torch.float32) / float(T)

    predicted = denoiser(x_t, time_frac)
    loss = ((predicted - noise) ** 2).mean()
    return loss.to(torch.float32)