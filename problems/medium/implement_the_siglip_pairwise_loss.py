import torch
import torch.nn.functional as F

def siglip_pairwise_loss(
    image_embeddings: torch.Tensor, text_embeddings: torch.Tensor,
    logit_scale: int | float, bias: int | float,
) -> dict:
    """
    Returns a dict: loss (scalar tensor), logits and pair_labels (floating tensors).
    """
    dtype = image_embeddings.dtype
    device = image_embeddings.device

    v = image_embeddings.to(torch.float32)
    t = text_embeddings.to(torch.float32)

    v = F.normalize(v, p=2, dim=1, eps=1e-12)
    t = F.normalize(t, p=2, dim=1, eps=1e-12)

    logits = logit_scale * (v @ t.T) + bias

    B = logits.shape[0]
    pair_labels = torch.full((B, B), -1.0, dtype=torch.float32, device=device)
    pair_labels.fill_diagonal_(1.0)

    signed = pair_labels * logits
    loss = -F.logsigmoid(signed).mean()

    return {
        "loss": loss.to(dtype),
        "logits": logits.to(dtype),
        "pair_labels": pair_labels.to(dtype),
    }
