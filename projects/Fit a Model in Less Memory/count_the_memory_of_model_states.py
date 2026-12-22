def training_memory(num_params: int, setup: str) -> dict:
    """
    Returns the bytes of weights, gradients, optimizer state, and their total.
    """
    table = {
        "fp32_sgd": (4, 4, 0),
        "fp32_momentum": (4, 4, 4),
        "fp32_adam": (4, 4, 8),
        "mixed_adam": (2, 2, 12),
        "frozen_bf16": (2, 0, 0),
    }
    w, g, o = table[setup]
    weights = w * num_params
    gradients = g * num_params
    optimizer = o * num_params
    return {
        "weights": int(weights),
        "gradients": int(gradients),
        "optimizer": int(optimizer),
        "total": int(weights + gradients + optimizer),
    }