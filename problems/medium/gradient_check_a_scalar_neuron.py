import torch

def neuron_gradient_check(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, h: float) -> tuple:
    """
    Returns five tensors: analytic/numerical weight gradients, analytic/numerical bias gradients, maximum error.
    """
    device = bias.device if isinstance(bias, torch.Tensor) else torch.device('cpu')

    x = inputs.to(torch.float64) if isinstance(inputs, torch.Tensor) else torch.tensor(inputs, dtype=torch.float64, device=device)
    w = weights.to(torch.float64) if isinstance(weights, torch.Tensor) else torch.tensor(weights, dtype=torch.float64, device=device)
    b = bias.to(torch.float64) if isinstance(bias, torch.Tensor) else torch.tensor(bias, dtype=torch.float64, device=device)

    def forward(w_, b_):
        z = torch.dot(w_, x) + b_ if x.numel() > 0 else b_
        return torch.tanh(z)

    y = forward(w, b)
    one_minus_y2 = 1.0 - y * y

    if w.numel() > 0:
        grad_w_analytic = one_minus_y2 * x
    else:
        grad_w_analytic = torch.zeros(0, dtype=torch.float64, device=device)
    grad_b_analytic = one_minus_y2

    if w.numel() > 0:
        grad_w_num = torch.empty_like(w)
        for i in range(w.numel()):
            w_pert = w.clone()
            w_pert[i] = w_pert[i] + h
            y_pert = forward(w_pert, b)
            grad_w_num[i] = (y_pert - y) / h
    else:
        grad_w_num = torch.zeros(0, dtype=torch.float64, device=device)

    b_pert = b + h
    y_pert_b = forward(w, b_pert)
    grad_b_num = (y_pert_b - y) / h

    diffs = []
    if w.numel() > 0:
        diffs.append(torch.abs(grad_w_analytic - grad_w_num))
    diffs.append(torch.abs(grad_b_analytic - grad_b_num).unsqueeze(0))
    all_diffs = torch.cat(diffs)
    max_disagreement = all_diffs.max()

    return (
        grad_w_analytic,
        grad_w_num,
        grad_b_analytic,
        grad_b_num,
        max_disagreement,
    )