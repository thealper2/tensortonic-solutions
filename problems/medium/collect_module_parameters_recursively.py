import torch

def recursive_parameter_collection(weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns a list of scalar parameter views and its integer count.
    """
    collected = []
    for W, b in zip(weights, biases):
        rows = W.shape[0]
        cols = W.shape[1]
        for r in range(rows):
            for c in range(cols):
                collected.append(W[r, c])
            collected.append(b[r])
    return collected, len(collected)