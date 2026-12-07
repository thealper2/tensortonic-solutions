import torch

def critical_batch_size(batch_sizes: torch.Tensor, steps_to_target: torch.Tensor, reached_mask: torch.Tensor) -> dict:
    """
    Returns a dict: examples (list), min_steps, min_examples, critical_batch_size.
    """
    B = batch_sizes.to(torch.float64)
    S = steps_to_target.to(torch.float64)
    mask = reached_mask.to(torch.bool)

    E = B * S

    examples = []
    for i in range(B.shape[0]):
        if bool(mask[i]):
            examples.append(float(E[i].item()))
        else:
            examples.append(None)

    reached_steps = S[mask]
    reached_examples = E[mask]

    min_steps = float(torch.min(reached_steps).item())
    min_examples = float(torch.min(reached_examples).item())
    critical_batch_size = min_examples / min_steps

    return {
        "examples": examples,
        "min_steps": min_steps,
        "min_examples": min_examples,
        "critical_batch_size": float(critical_batch_size),
    }
