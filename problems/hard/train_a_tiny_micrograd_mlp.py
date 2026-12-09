import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    dtype = inputs.dtype
    device = inputs.device

    W = [w.detach().clone().to(dtype=dtype, device=device) for w in weights]
    b = [bb.detach().clone().to(dtype=dtype, device=device) for bb in biases]

    x = inputs.detach().to(dtype=dtype, device=device)
    y = targets.detach().to(dtype=dtype, device=device)

    loss_history = []
    n_layers = len(W)
    B = x.shape[0]

    def forward(W, b):
        H = x
        activations = [H]
        for l in range(n_layers):
            Z = H @ W[l].transpose(0, 1) + b[l]
            H = torch.tanh(Z)
            activations.append(H)
        return H, activations

    for _ in range(steps):
        pred, activations = forward(W, b)
        p = pred.squeeze(-1)
        loss = ((p - y) ** 2).sum() if B > 0 else torch.tensor(0.0, dtype=dtype, device=device)
        loss_history.append(loss.clone())

        if B == 0:
            continue

        dL_dp = 2.0 * (p - y)
        dZ = (dL_dp * (1.0 - p ** 2)).unsqueeze(-1)

        grads_W = [None] * n_layers
        grads_b = [None] * n_layers

        for l in range(n_layers - 1, -1, -1):
            H_prev = activations[l]
            dW = dZ.transpose(0, 1) @ H_prev
            db = dZ.sum(dim=0)
            grads_W[l] = dW
            grads_b[l] = db

            if l > 0:
                H_prev_out = activations[l]
                dH_prev = dZ @ W[l]
                dZ = dH_prev * (1.0 - H_prev_out ** 2)

        for l in range(n_layers):
            W[l] = W[l] - learning_rate * grads_W[l]
            b[l] = b[l] - learning_rate * grads_b[l]

    final_pred, _ = forward(W, b)
    final_pred_flat = final_pred.squeeze(-1)
    final_loss = ((final_pred_flat - y) ** 2).sum() if B > 0 else torch.tensor(0.0, dtype=dtype, device=device)

    return (final_pred_flat, final_loss, W, b, loss_history)