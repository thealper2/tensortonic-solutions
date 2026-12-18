import torch

def data_parallel_gradient_sync(parameter_replicas: list, gradient_replicas: list, learning_rate: float) -> dict:
    """
    Returns a dict: mean_gradients (tensor list), updated_replicas (rank-ordered tensor lists).
    """
    R = len(parameter_replicas)
    num_params = len(parameter_replicas[0])

    mean_gradients = []
    updated_replicas = [[] for _ in range(R)]

    for j in range(num_params):
        param = parameter_replicas[0][j]
        acc = torch.zeros_like(param, dtype=torch.float32)
        for r in range(R):
            grads = gradient_replicas[r]
            if grads is not None and j < len(grads) and grads[j] is not None:
                acc = acc + grads[j].to(torch.float32)
        mean_g = (acc / R).to(param.dtype)
        mean_gradients.append(mean_g)

        updated = (param.to(torch.float32) - learning_rate * mean_g.to(torch.float32)).to(param.dtype)

        for r in range(R):
            updated_replicas[r].append(updated.clone())

    return {
        "mean_gradients": mean_gradients,
        "updated_replicas": updated_replicas,
    }