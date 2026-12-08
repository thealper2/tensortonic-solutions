import torch

def noise_prediction_loss(x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor, alpha_bars: torch.Tensor, weight: torch.Tensor, time_weight: torch.Tensor, bias: torch.Tensor) -> dict:
    """
    Returns a dict with the batch loss as a Python float under "loss" and the per-sample losses of shape (B,) under "per_sample_loss".
    """
    B = x0.shape[0]
    D = x0.reshape(B, -1).shape[1]
    T = alpha_bars.shape[0]

    x0f = x0.reshape(B, D).to(torch.float32)
    noisef = noise.reshape(B, D).to(torch.float32)
    ab = alpha_bars.to(torch.float32)[timesteps].reshape(B, 1)
    weightf = weight.to(torch.float32)
    twf = time_weight.to(torch.float32)
    biasf = bias.to(torch.float32)

    t = timesteps.to(torch.float32).reshape(B, 1) / T

    xt = torch.sqrt(ab) * x0f + torch.sqrt(1.0 - ab) * noisef

    pred = xt @ weightf + t * twf.unsqueeze(0) + biasf.unsqueeze(0)

    per_sample = ((pred - noisef) ** 2).mean(dim=1)
    loss = per_sample.mean()

    return {
        "loss": float(loss.item()),
        "per_sample_loss": per_sample.to(x0.dtype),
    }