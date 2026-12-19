import math
import torch

def hyperparameter_scaling_fit(
    model_scales: torch.Tensor, learning_rates: torch.Tensor,
    batch_sizes: torch.Tensor, measured_losses: torch.Tensor,
    target_scale: int | float,
) -> dict:
    """
    Returns a dict of optima, scaling coefficients/exponents, residual tensors and target predictions.
    """
    device = model_scales.device
    num_scales = model_scales.shape[0]
    num_lrs = learning_rates.shape[0]
    num_bs = batch_sizes.shape[0]
    
    optima = []
    best_lrs = []
    best_bs = []
    
    for i in range(num_scales):
        grid = measured_losses[i]
        flat = grid.reshape(-1)
        min_idx = int(torch.argmin(flat).item())
        lr_idx, bs_idx = divmod(min_idx, num_bs)
        lr_val = float(learning_rates[lr_idx].item())
        bs_val = float(batch_sizes[bs_idx].item())
        loss_val = float(grid[lr_idx, bs_idx].item())
        optima.append({
            "model_scale": float(model_scales[i].item()),
            "learning_rate": lr_val,
            "batch_size": bs_val,
            "loss": loss_val,
        })
        best_lrs.append(lr_val)
        best_bs.append(bs_val)
    
    S = model_scales.to(torch.float64)
    logS = torch.log(S)
    n = num_scales
    X = torch.stack([torch.ones(n, dtype=torch.float64, device=device), logS], dim=1)
    
    lr_t = torch.tensor(best_lrs, dtype=torch.float64, device=device)
    log_lr = torch.log(lr_t)
    sol_lr = torch.linalg.lstsq(X, log_lr).solution
    log_a_lr = float(sol_lr[0].item())
    b_lr = float(sol_lr[1].item())
    a_lr = math.exp(log_a_lr)
    
    lr_fitted_log = log_a_lr + b_lr * logS
    lr_residuals = (log_lr - lr_fitted_log).to(torch.float64)
    
    bs_t = torch.tensor(best_bs, dtype=torch.float64, device=device)
    log_bs = torch.log(bs_t)
    sol_bs = torch.linalg.lstsq(X, log_bs).solution
    log_a_bs = float(sol_bs[0].item())
    b_bs = float(sol_bs[1].item())
    a_bs = math.exp(log_a_bs)
    
    bs_fitted_log = log_a_bs + b_bs * logS
    bs_residuals = (log_bs - bs_fitted_log).to(torch.float64)
    
    target_lr = a_lr * (float(target_scale) ** b_lr)
    target_bs = a_bs * (float(target_scale) ** b_bs)
    
    return {
        "optima": optima,
        "learning_rate_coefficient": float(a_lr),
        "learning_rate_exponent": float(b_lr),
        "batch_size_coefficient": float(a_bs),
        "batch_size_exponent": float(b_bs),
        "target_learning_rate": float(target_lr),
        "target_batch_size": float(target_bs),
        "learning_rate_residuals": lr_residuals,
        "batch_size_residuals": bs_residuals,
    }
