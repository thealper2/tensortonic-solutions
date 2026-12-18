import torch

def sgd_training_step(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, learning_rate: float) -> tuple:
    """
    Returns old loss, new loss, updated weights, updated bias, weight gradients, and bias gradient.
    """
    w = weights.clone()
    b = bias.clone()
    x = inputs
    y = targets
    lr = learning_rate

    z = torch.mv(x, w) + b if x.shape[0] > 0 else torch.zeros(0, dtype=x.dtype, device=x.device)
    p = torch.tanh(z)

    residual = p - y
    loss_before = torch.sum(residual ** 2)

    delta = 2.0 * residual * (1.0 - p ** 2)

    if x.shape[0] > 0:
        dw = torch.mv(x.t(), delta)
        db = torch.sum(delta)
    else:
        dw = torch.zeros_like(w)
        db = torch.zeros_like(b)

    w_new = w - lr * dw
    b_new = b - lr * db

    z_new = torch.mv(x, w_new) + b_new if x.shape[0] > 0 else torch.zeros(0, dtype=x.dtype, device=x.device)
    p_new = torch.tanh(z_new)
    loss_after = torch.sum((p_new - y) ** 2)

    return (loss_before, loss_after, w_new, b_new, dw, db)