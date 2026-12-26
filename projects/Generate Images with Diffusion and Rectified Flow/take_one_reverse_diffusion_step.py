import torch


def reverse_step(x_t: torch.Tensor, predicted_noise: torch.Tensor, alpha_bar_t: float, alpha_bar_prev: float, noise: torch.Tensor) -> torch.Tensor:
    """
    Returns the sample one step less noisy, same shape as x_t.
    """
    x = x_t.to(torch.float32)
    eps = predicted_noise.to(torch.float32)
    z = noise.to(torch.float32)
    
    beta = 1.0 - alpha_bar_t / alpha_bar_prev
    
    mean = (1.0 / (1.0 - beta) ** 0.5) * (x - (beta / (1.0 - alpha_bar_t) ** 0.5) * eps)
    
    variance = ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * beta
    sigma = variance ** 0.5
    
    x_prev = mean + sigma * z
    return x_prev.to(torch.float32)