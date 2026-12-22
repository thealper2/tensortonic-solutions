import math
import torch


def grouped_query_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns causal attention where groups of query heads share one key and value head.
    """
    q = q.to(torch.float64)
    k = k.to(torch.float64)
    v = v.to(torch.float64)

    Hq = q.shape[0]
    Hkv = k.shape[0]
    T = q.shape[1]
    d = q.shape[2]

    g = Hq // Hkv

    outputs = []
    for h in range(Hq):
        kv_idx = h // g
        qh = q[h]
        kh = k[kv_idx]
        vh = v[kv_idx]

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(d)

        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float('-inf'))

        weights = torch.softmax(scores, dim=-1)
        out = weights @ vh
        outputs.append(out)

    return torch.stack(outputs, dim=0).to(torch.float64)