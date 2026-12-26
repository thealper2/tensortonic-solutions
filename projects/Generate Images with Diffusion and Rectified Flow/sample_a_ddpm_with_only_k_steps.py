from typing import Callable

import torch


def ddpm_sample(denoiser: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                noise: torch.Tensor, alpha_bars: torch.Tensor, num_steps: int, step_noises: torch.Tensor) -> torch.Tensor:
    """
    Returns the (B, D) float32 samples after walking back through K of the T steps.
    """
    x = noise.to(torch.float32).clone()
    B, D = x.shape
    T = alpha_bars.shape[0]
    K = num_steps
    ab = alpha_bars.to(torch.float32)
    
    if K == 1:
        kept = [T - 1]
    else:
        kept = [ (i * (T - 1)) // (K - 1) for i in range(K) ]
    
    order = kept[::-1]
    
    for j, s in enumerate(order):
        t = torch.full((B,), s / float(T), dtype=torch.float32, device=x.device)
        eps = denoiser(x, t)
        
        alpha_bar_s = ab[s]
        if j + 1 < len(order):
            alpha_bar_prev = ab[order[j + 1]]
        else:
            alpha_bar_prev = 1.0
        
        beta = 1.0 - alpha_bar_s / alpha_bar_prev
        mean = (1.0 / (1.0 - beta) ** 0.5) * (x - (beta / (1.0 - alpha_bar_s) ** 0.5) * eps)
        variance = ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_s)) * beta
        sigma = variance ** 0.5
        
        z = step_noises[j].to(torch.float32)
        x = mean + sigma * z
    
    return x.to(torch.float32)