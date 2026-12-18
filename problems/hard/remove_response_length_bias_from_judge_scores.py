import torch

def judge_length_debiasing(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    length_differences: torch.Tensor, outcomes: torch.Tensor,
    steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: length_coefficient (float), debiased_probabilities and model_win_rates (float64 tensors).
    """
    device = outcomes.device if isinstance(outcomes, torch.Tensor) else torch.device('cpu')

    ma = model_a.to(device=device, dtype=torch.long) if isinstance(model_a, torch.Tensor) else torch.tensor(model_a, dtype=torch.long, device=device)
    mb = model_b.to(device=device, dtype=torch.long) if isinstance(model_b, torch.Tensor) else torch.tensor(model_b, dtype=torch.long, device=device)
    delta = length_differences.to(device=device, dtype=torch.float64) if isinstance(length_differences, torch.Tensor) else torch.tensor(length_differences, dtype=torch.float64, device=device)
    y = outcomes.to(device=device, dtype=torch.float64) if isinstance(outcomes, torch.Tensor) else torch.tensor(outcomes, dtype=torch.float64, device=device)

    M = y.shape[0]
    u = torch.zeros(num_models, dtype=torch.float64, device=device)
    beta = torch.tensor(0.0, dtype=torch.float64, device=device)

    if M > 0:
        for _ in range(steps):
            logits = u[ma] - u[mb] + beta * delta
            p = torch.sigmoid(logits)

            d_logit = (p - y) / M

            grad_u = torch.zeros_like(u)
            grad_u.index_add_(0, ma, d_logit)
            grad_u.index_add_(0, mb, -d_logit)

            grad_beta = torch.sum(d_logit * delta)

            u_new = u - learning_rate * grad_u
            beta_new = beta - learning_rate * grad_beta

            u_new = u_new - u_new.mean()

            u = u_new
            beta = beta_new

    if M > 0:
        debiased = torch.sigmoid(u[ma] - u[mb])
    else:
        debiased = torch.zeros(0, dtype=torch.float64, device=device)

    win_rates = torch.full((num_models,), 0.5, dtype=torch.float64, device=device)
    if M > 0:
        count_a = torch.bincount(ma, minlength=num_models).to(torch.float64)
        sum_a = torch.zeros(num_models, dtype=torch.float64, device=device)
        sum_a.index_add_(0, ma, debiased)

        count_b = torch.bincount(mb, minlength=num_models).to(torch.float64)
        sum_b = torch.zeros(num_models, dtype=torch.float64, device=device)
        sum_b.index_add_(0, mb, 1.0 - debiased)

        total_count = count_a + count_b
        total_sum = sum_a + sum_b

        seen = total_count > 0
        win_rates[seen] = total_sum[seen] / total_count[seen]

    return {
        "length_coefficient": float(beta.item()),
        "debiased_probabilities": debiased,
        "model_win_rates": win_rates,
    }
