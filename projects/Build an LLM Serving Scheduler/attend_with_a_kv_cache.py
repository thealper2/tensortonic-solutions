import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    cache_k = cache_k.to(torch.float32)
    cache_v = cache_v.to(torch.float32)

    d = q.shape[0]

    new_cache_k = torch.cat([cache_k, k.unsqueeze(0)], dim=0)
    new_cache_v = torch.cat([cache_v, v.unsqueeze(0)], dim=0)

    scores = (new_cache_k @ q) / math.sqrt(d)
    weights = torch.softmax(scores, dim=0)
    output = weights @ new_cache_v

    return {
        "output": output.to(torch.float32),
        "cache_k": new_cache_k.to(torch.float32),
        "cache_v": new_cache_v.to(torch.float32),
    }