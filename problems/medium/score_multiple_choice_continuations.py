import torch

def multiple_choice_likelihood(
    logits: torch.Tensor, token_ids: torch.Tensor, continuation_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: choice_scores (floating tensor), predicted_indices (int64 tensor).
    """
    log_probs = torch.log_softmax(logits, dim=-1)

    target_log_probs = log_probs.gather(
        dim=-1,
        index=token_ids.unsqueeze(-1)
    ).squeeze(-1)

    masked = target_log_probs * continuation_mask.to(target_log_probs.dtype)

    choice_scores = masked.sum(dim=-1)

    predicted_indices = torch.argmax(choice_scores, dim=-1).to(torch.int64)

    return {
        "choice_scores": choice_scores,
        "predicted_indices": predicted_indices,
    }
