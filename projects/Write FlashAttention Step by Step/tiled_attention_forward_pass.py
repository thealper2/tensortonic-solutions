import math
import torch


def tiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_q: int, block_k: int) -> dict:
    """
    Returns the attention output and the log-sum-exp of each query's scores, computed tile by tile.
    """
    q = q.to(torch.float64)
    k = k.to(torch.float64)
    v = v.to(torch.float64)
    
    n_q = q.shape[0]
    n_k = k.shape[0]
    d = q.shape[1]
    d_v = v.shape[1]
    scale = 1.0 / math.sqrt(d)
    
    output = torch.zeros(n_q, d_v, dtype=torch.float64, device=q.device)
    lse = torch.zeros(n_q, dtype=torch.float64, device=q.device)
    
    for qs in range(0, n_q, block_q):
        q_tile = q[qs:qs + block_q]
        Bq = q_tile.shape[0]
        
        m = torch.full((Bq,), float('-inf'), dtype=torch.float64, device=q.device)
        l = torch.zeros(Bq, dtype=torch.float64, device=q.device)
        acc = torch.zeros(Bq, d_v, dtype=torch.float64, device=q.device)
        
        for ks in range(0, n_k, block_k):
            k_tile = k[ks:ks + block_k]
            v_tile = v[ks:ks + block_k]
            
            scores = (q_tile @ k_tile.T) * scale
            
            tile_max = scores.max(dim=-1).values
            m_new = torch.maximum(m, tile_max)
            
            alpha = torch.exp(m - m_new)
            p = torch.exp(scores - m_new[:, None])
            
            l = l * alpha + p.sum(dim=-1)
            acc = acc * alpha[:, None] + p @ v_tile
            
            m = m_new
        
        output[qs:qs + block_q] = acc / l[:, None]
        lse[qs:qs + block_q] = m + torch.log(l)
    
    return {
        "output": output,
        "logsumexp": lse,
    }