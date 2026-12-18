import torch

def squared_error_loss_gradients(predictions: torch.Tensor, targets: torch.Tensor) -> tuple:
    """
    Returns a scalar loss tensor and a prediction-shaped gradient tensor.
    """
    diff = predictions - targets
    loss = torch.sum(diff * diff)
    grad = 2.0 * diff
    return loss, grad