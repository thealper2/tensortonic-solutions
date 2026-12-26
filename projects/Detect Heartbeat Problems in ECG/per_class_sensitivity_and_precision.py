import torch


def per_class_metrics(predicted: torch.Tensor, truth: torch.Tensor, num_classes: int) -> dict:
    """
    Returns {"confusion", "sensitivity", "precision"} as Python lists.
    """
    pred = predicted.to(torch.int64).tolist()
    true = truth.to(torch.int64).tolist()
    
    C = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(true, pred):
        C[t][p] += 1
    
    sensitivity = []
    precision = []
    for c in range(num_classes):
        row_sum = sum(C[c])
        col_sum = sum(C[t][c] for t in range(num_classes))
        sensitivity.append(C[c][c] / row_sum if row_sum > 0 else 0.0)
        precision.append(C[c][c] / col_sum if col_sum > 0 else 0.0)
    
    return {
        "confusion": C,
        "sensitivity": [float(v) for v in sensitivity],
        "precision": [float(v) for v in precision],
    }