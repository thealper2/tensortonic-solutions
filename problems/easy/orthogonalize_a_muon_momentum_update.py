import torch

def muon_spectral_update(
    parameter: torch.Tensor, gradient: torch.Tensor,
    previous_momentum: torch.Tensor, momentum_coefficient: int | float,
    learning_rate: int | float,
) -> dict:
    """
    Returns a dict of tensors: new_parameter, new_momentum, orthogonalized_update.
    """
    dtype = parameter.dtype
    device = parameter.device

    new_momentum = momentum_coefficient * previous_momentum + gradient

    B32 = new_momentum.to(torch.float32)
    U, S, Vh = torch.linalg.svd(B32, full_matrices=False)
    orthogonalized = (U @ Vh).to(dtype)

    new_parameter = parameter - learning_rate * orthogonalized

    return {
        "new_parameter": new_parameter,
        "new_momentum": new_momentum,
        "orthogonalized_update": orthogonalized,
    }