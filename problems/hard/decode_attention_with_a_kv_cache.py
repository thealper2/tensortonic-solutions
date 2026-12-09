import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    dtype = query.dtype
    device = query.device

    B, Hq, D = query.shape
    Bk, Hkv, Dk = new_key.shape

    new_key_cache = torch.cat([key_cache, new_key.unsqueeze(2)], dim=2)
    new_value_cache = torch.cat([value_cache, new_value.unsqueeze(2)], dim=2)

    S_new = new_key_cache.shape[2]
    G = Hq // Hkv

    q = query.to(torch.float32)
    K = new_key_cache.to(torch.float32)
    V = new_value_cache.to(torch.float32)

    Kx = K.unsqueeze(2).expand(B, Hkv, G, S_new, D).reshape(B, Hq, S_new, D)
    Vx = V.unsqueeze(2).expand(B, Hkv, G, S_new, D).reshape(B, Hq, S_new, D)

    scores = torch.matmul(q.unsqueeze(2), Kx.transpose(-2, -1)).squeeze(2)
    scores = scores / math.sqrt(D)

    attn = torch.softmax(scores, dim=-1)

    out = torch.matmul(attn.unsqueeze(2), Vx).squeeze(2)

    return {
        "output": out.to(dtype),
        "new_key_cache": new_key_cache.to(dtype),
        "new_value_cache": new_value_cache.to(dtype),
    }