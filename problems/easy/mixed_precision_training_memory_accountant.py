import math


def memory_accountant(
    param_shapes: list[list[int]], param_bytes_per_element: int,
    grad_bytes_per_element: int, activation_shapes: list[list[int]],
    activation_bytes_per_element: int, optimizer: str,
    optimizer_bytes_per_element: int,
) -> dict:
    """
    Returns integer byte counts for parameters, gradients, activations, optimizer_state, and total.
    """
    total_elements = lambda shapes: sum(math.prod(shape) for shape in shapes)

    n_params = total_elements(param_shapes)
    n_acts = total_elements(activation_shapes)

    parameters = n_params * param_bytes_per_element
    gradients = n_params * grad_bytes_per_element
    activations = n_acts * activation_bytes_per_element

    if optimizer == "sgd":
        state_mult = 0
    elif optimizer == "adagrad":
        state_mult = 1
    elif optimizer == "adam":
        state_mult = 2
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")

    optimizer_state = state_mult * n_params * optimizer_bytes_per_element

    total = parameters + gradients + activations + optimizer_state

    return {
        "parameters": parameters,
        "gradients": gradients,
        "activations": activations,
        "optimizer_state": optimizer_state,
        "total": total,
    }