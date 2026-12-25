import torch
import torch.nn.functional as F


def masked_metrics(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> dict:
    """
    Returns the mean cross-entropy loss and the accuracy over the papers where mask is True.
    """
    logits = logits.to(torch.float32)
    labels = labels.to(torch.long)
    mask = mask.to(torch.bool)

    selected_logits = logits[mask]
    selected_labels = labels[mask]

    loss = F.cross_entropy(selected_logits, selected_labels)

    preds = torch.argmax(selected_logits, dim=1)
    accuracy = (preds == selected_labels).float().mean()

    return {
        "loss": float(loss.item()),
        "accuracy": float(accuracy.item()),
    }