import torch

def gradient_accumulation_step(
    param: torch.Tensor, microbatch_inputs: list[torch.Tensor],
    microbatch_targets: list[torch.Tensor], lr: float,
) -> dict:
    """
    Returns new_param and full_grad tensors in a dictionary.
    """
    dtype = param.dtype
    device = param.device

    w = param.detach().clone().requires_grad_(True)

    total_n = sum(int(X.shape[0]) for X in microbatch_inputs)

    full_grad = torch.zeros_like(param)

    for X, y in zip(microbatch_inputs, microbatch_targets):
        m = int(X.shape[0])
        Xd = X.detach().to(dtype=dtype, device=device)
        yd = y.detach().to(dtype=dtype, device=device)

        pred = Xd @ w
        loss = ((pred - yd) ** 2).sum() / total_n
        loss.backward()

        full_grad += w.grad.detach()
        w.grad.zero_()

    new_param = param.detach() - lr * full_grad

    return {"new_param": new_param, "full_grad": full_grad}