import torch
import torch.nn.functional as F


def tensor_parallel_mlp(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
                        b2: torch.Tensor, workers: int) -> dict:
    """
    Runs a two-layer MLP split across workers and returns each worker's partial output and the all-reduced output.
    """
    x = x.to(torch.float32)
    w1 = w1.to(torch.float32)
    b1 = b1.to(torch.float32)
    w2 = w2.to(torch.float32)
    b2 = b2.to(torch.float32)

    H = w1.shape[0]
    h = H // workers

    partials = []
    for i in range(workers):
        start = i * h
        end = (i + 1) * h

        w1_i = w1[start:end, :]
        b1_i = b1[start:end]
        w2_i = w2[:, start:end]

        hidden = F.gelu(x @ w1_i.T + b1_i)
        partial = hidden @ w2_i.T
        partials.append(partial)

    partials_t = torch.stack(partials, dim=0).to(torch.float32)
    output = partials_t.sum(dim=0) + b2
    return {
        "partials": partials_t,
        "output": output.to(torch.float32),
    }