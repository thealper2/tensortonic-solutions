import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    x = inputs.detach().to(dtype=weight_matrix.dtype, device=weight_matrix.device)
    W = weight_matrix
    b = biases

    a = torch.mv(W, x) + b

    if nonlinear:
        a = torch.tanh(a)

    return a