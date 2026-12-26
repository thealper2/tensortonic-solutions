from typing import Callable

import torch


def euler_sample(velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], noise: torch.Tensor, num_steps: int) -> torch.Tensor:
    """
    Returns the (B, D) float32 points reached at time 1.
    """
    x = noise.to(torch.float32).clone()
    B = x.shape[0]
    dt = 1.0 / num_steps
    
    for k in range(num_steps):
        t = torch.full((B,), k * dt, dtype=torch.float32, device=x.device)
        v = velocity(x, t)
        x = x + dt * v
    
    return x.to(torch.float32)