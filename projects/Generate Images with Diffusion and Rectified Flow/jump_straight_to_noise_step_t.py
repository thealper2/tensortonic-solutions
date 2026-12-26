import torch


def noisy_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alpha_bars: torch.Tensor) -> torch.Tensor:
    """
    Returns x_t, the same shape as x0: each example noised to its own step in one jump.
    """
    x = x0.to(torch.float32)
    n = noise.to(torch.float32)
    ab = alpha_bars.to(torch.float32)
    idx = t.to(torch.long)
    
    B = x.shape[0]
    ab_sel = ab[idx]
    
    view_shape = [B] + [1] * (x.dim() - 1)
    ab_view = ab_sel.view(*view_shape)
    
    sqrt_ab = torch.sqrt(ab_view)
    sqrt_1mab = torch.sqrt(1.0 - ab_view)
    
    result = sqrt_ab * x + sqrt_1mab * n
    return result.to(torch.float32)