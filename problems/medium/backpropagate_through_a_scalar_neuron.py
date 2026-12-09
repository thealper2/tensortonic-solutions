import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    a = torch.sum(weights * inputs) + bias
    y = torch.tanh(a)

    delta = upstream_gradient * (1 - y.square())

    grad_inputs = delta * weights
    grad_weights = delta * inputs
    grad_bias = delta

    return (y, grad_inputs, grad_weights, grad_bias)
