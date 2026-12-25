import torch


def smoothing_curve(a_hat: torch.Tensor, features: torch.Tensor, steps: int) -> list:
    """
    Returns the mean pairwise cosine similarity of the paper vectors after 0, 1, ..., steps averaging steps.
    """
    a_hat = a_hat.to(torch.float32)
    H = features.to(torch.float32)

    n = H.shape[0]

    def mean_pairwise_cosine(X):
        norms = X.norm(dim=1, keepdim=True)
        unit = X @ norms
        sim = unit / unit.T
        total = sim.sum() - sim.diagonal().sum()
        return float((total / (n * (n - 1))).item())

    result = [mean_pairwise_cosine(H)]

    for _ in range(steps):
        H = a_hat @ H
        result.append(mean_pairwise_cosine(H))

    return result
