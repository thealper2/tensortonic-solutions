import torch

def noise_prediction_loss(x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor, alpha_bars: torch.Tensor, weight: torch.Tensor, time_weight: torch.Tensor, bias: torch.Tensor) -> dict:
    """
    Returns a dict with the batch loss as a Python float under "loss" and the per-sample losses of shape (B,) under "per_sample_loss".
    """
    B = x0.shape[0]
    D = x0.reshape(B, -1).shape[1]
    T = alpha_bars.shape[0]

    dt = x0.dtype

    x0f = x0.reshape(B, D).to(dt)
    noisef = noise.reshape(B, D).to(dt)
    ab = alpha_bars.to(dt)[timesteps].reshape(B, 1)
    weightf = weight.to(dt)
    twf = time_weight.to(dt)
    biasf = bias.to(dt)

    t = timesteps.to(dt).reshape(B, 1) / T

    xt = torch.sqrt(ab) * x0f + torch.sqrt(1.0 - ab) * noisef

    pred = xt @ weightf + t * twf.unsqueeze(0) + biasf.unsqueeze(0)

    per_sample = ((pred - noisef) ** 2).mean(dim=1)
    loss = per_sample.mean()

    return {
        "loss": float(loss.item()),
        "per_sample_loss": per_sample.to(dt),
    }