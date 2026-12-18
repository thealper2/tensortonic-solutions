import torch

def speculative_sampling(
    draft_tokens: torch.Tensor, draft_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor, acceptance_random_values: torch.Tensor,
    residual_random_value: int | float,
) -> dict:
    """
    Returns a dict: tokens (int64 tensor), accepted_count (int), rejected_at (int or None).
    """
    device = draft_tokens.device
    num_positions = draft_tokens.shape[0]

    accepted = []
    accepted_count = 0
    rejected_at = None

    for i in range(num_positions):
        x = int(draft_tokens[i].item())
        q = draft_probabilities[i].to(torch.float64)
        p = target_probabilities[i].to(torch.float64)
        a_rand = float(acceptance_random_values[i])

        q_x = float(q[x].item())
        p_x = float(p[x].item())

        if q_x == 0.0:
            a_i = 1.0 if p_x > 0.0 else 0.0
        else:
            a_i = min(1.0, p_x / q_x)

        if a_rand < a_i:
            accepted.append(x)
            accepted_count += 1
        else:
            diff = torch.clamp(p - q, min=0.0)
            total = diff.sum()
            if total.item() > 0:
                r = diff / total
            else:
                r = torch.zeros_like(diff)

            cumsum = torch.cumsum(r, dim=0)
            chosen = None
            for v in range(r.shape[0]):
                if float(cumsum[v].item()) > residual_random_value:
                    chosen = v
                    break
            if chosen is None:
                positive = torch.nonzero(r > 0, as_tuple=False).flatten()
                if positive.numel() > 0:
                    chosen = int(positive[-1].item())
                else:
                    chosen = int(torch.argmax(p).item())

            accepted.append(chosen)
            rejected_at = i
            break

    tokens = torch.tensor(accepted, dtype=torch.int64, device=device)

    return {
        "tokens": tokens,
        "accepted_count": int(accepted_count),
        "rejected_at": rejected_at,
    }