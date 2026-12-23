import torch


def precision_recall_f1(predicted: torch.Tensor, truth: torch.Tensor) -> dict:
    """
    Returns {"precision", "recall", "f1"} for frame-by-frame speech decisions, as Python floats.
    """
    p = predicted.to(torch.bool)
    t = truth.to(torch.bool)

    hits = int((p & t).sum().item())
    pred_pos = int(p.sum().item())
    true_pos = int(t.sum().item())

    precision = hits / pred_pos if pred_pos > 0 else 0.0
    recall = hits / true_pos if true_pos > 0 else 0.0

    denom = precision + recall
    f1 = 2 * precision * recall / denom if denom > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }