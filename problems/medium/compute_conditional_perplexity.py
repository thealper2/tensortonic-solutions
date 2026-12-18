import torch

def conditional_perplexity(
    logits: torch.Tensor, target_ids: torch.Tensor, response_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: negative_log_likelihood (float), perplexity (float), selected_token_count (int).
    """
    log_probs = torch.log_softmax(logits, dim=-1)

    target_log_probs = log_probs.gather(
        dim=-1,
        index=target_ids.unsqueeze(-1)
    ).squeeze(-1)

    selected = target_log_probs[response_mask]
    selected_count = int(response_mask.sum().item())

    if selected_count == 0:
        return {
            "negative_log_likelihood": 0.0,
            "perplexity": 1.0,
            "selected_token_count": 0,
        }

    nll = -selected.to(torch.float64).mean()
    ppl = torch.exp(nll)

    return {
        "negative_log_likelihood": float(nll.item()),
        "perplexity": float(ppl.item()),
        "selected_token_count": selected_count,
    }