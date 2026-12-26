import torch
import torch.nn.functional as F


def in_batch_softmax_loss(user_vecs: torch.Tensor, item_vecs: torch.Tensor, temperature: float) -> float:
    """
    Returns the mean in-batch softmax cross-entropy, where user i's correct item is item i.
    """
    u = user_vecs.to(torch.float32)
    i = item_vecs.to(torch.float32)

    logits = (u @ i.T) / float(temperature)
    B = u.shape[0]
    targets = torch.arange(B, device=logits.device)

    loss = F.cross_entropy(logits, targets)
    return float(loss.item())
