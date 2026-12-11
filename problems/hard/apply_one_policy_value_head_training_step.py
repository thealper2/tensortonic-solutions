import torch

def policy_value_training_step(
    features: torch.Tensor,
    policy_weight: torch.Tensor,
    policy_bias: torch.Tensor,
    value_weight: torch.Tensor,
    value_bias: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    learning_rate: float,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns detached float32 tensors: loss, policy weight/bias, value weight/bias.
    """
    X = features.to(torch.float32)
    Wp = policy_weight.detach().clone().to(torch.float32).requires_grad_(True)
    bp = policy_bias.detach().clone().to(torch.float32).requires_grad_(True)
    wv = value_weight.detach().clone().to(torch.float32).requires_grad_(True)
    bv = value_bias.detach().clone().to(torch.float32).requires_grad_(True)

    pi = target_policies.to(torch.float32)
    z = target_values.to(torch.float32)

    B = X.shape[0]

    logits = X @ Wp.transpose(0, 1) + bp
    logp = torch.log_softmax(logits, dim=1)
    policy_loss = -(pi * logp).sum(dim=1).mean()

    v = torch.tanh(X @ wv + bv.reshape(-1)[:1]).reshape(-1)
    value_loss = ((v - z) ** 2).mean()

    reg = l2_coefficient * (
        (Wp ** 2).sum() + (bp ** 2).sum() + (wv ** 2).sum() + (bv ** 2).sum()
    )

    loss = policy_loss + value_loss + reg

    grads = torch.autograd.grad(loss, (Wp, bp, wv, bv))

    with torch.no_grad():
        new_Wp = Wp - learning_rate * grads[0]
        new_bp = bp - learning_rate * grads[1]
        new_wv = wv - learning_rate * grads[2]
        new_bv = bv - learning_rate * grads[3]

    new_bv = new_bv.reshape(value_bias.shape)

    return (
        loss.detach().to(torch.float32),
        new_Wp.detach().to(torch.float32),
        new_bp.detach().to(torch.float32),
        new_wv.detach().to(torch.float32),
        new_bv.detach().to(torch.float32),
    )
