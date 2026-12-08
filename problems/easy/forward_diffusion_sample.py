import torch

def forward_diffusion_sample(x0: torch.Tensor, timesteps: torch.Tensor, alpha_bars: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """
    Returns the noisy samples x_t with the same shape and dtype as x0.
    """
    ab = alpha_bars[timesteps]
    shape = (-1,) + (1,) * (x0.dim() - 1)
    ab = ab.view(shape)
    return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise