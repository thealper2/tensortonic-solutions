def diloco_outer_step(global_params: list[float], worker_params: list[list[float]], momentum: list[float],
                      outer_lr: float, outer_momentum: float, nesterov: bool) -> dict:
    """
    Returns the outer gradient, the new momentum buffer and the new global parameters after one DiLoCo outer step.
    """
    n = len(global_params)
    k = len(worker_params)

    outer_gradient = []
    for i in range(n):
        avg = sum(worker_params[w][i] for w in range(k)) / k
        outer_gradient.append(global_params[i] - avg)

    new_momentum = []
    for i in range(n):
        new_momentum.append(outer_momentum * momentum[i] + outer_gradient[i])

    new_params = []
    for i in range(n):
        if nesterov:
            step = outer_gradient[i] + outer_momentum * new_momentum[i]
        else:
            step = new_momentum[i]
        new_params.append(global_params[i] - outer_lr * step)

    return {
        "outer_gradient": outer_gradient,
        "momentum": new_momentum,
        "params": new_params,
    }