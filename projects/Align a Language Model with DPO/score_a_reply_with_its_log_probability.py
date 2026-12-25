import torch
import torch.nn.functional as F


def sequence_logprob(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the total log-probability of the masked tokens of every sequence.
    """
    logits = logits.to(torch.float32)
    tokens = tokens.to(torch.long)
    mask = mask.to(torch.float32)

    logits_shifted = logits[:, :-1, :]
    tokens_shifted = tokens[:, 1:]
    mask_shifted = mask[:, 1:]

    log_probs = F.log_softmax(logits_shifted, dim=-1)

    gathered = log_probs.gather(2, tokens_shifted.unsqueeze(2)).squeeze(2)

    masked = gathered * mask_shifted
    total = masked.sum(dim=1)

    return total.to(torch.float32)