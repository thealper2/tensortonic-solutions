import torch

def qsa_sparse_attention(block_scores: torch.Tensor, block_size: int, token_budget: int, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the sparse attention output shaped (seq_len, heads, head_dim) and the boolean token selection mask shaped (seq_len, seq_len).
    """
    T = queries.shape[0]
    H = queries.shape[1]
    d = queries.shape[2]
    r = block_size
    KB = token_budget // r
    num_blocks = block_scores.shape[1]
    device = queries.device
    dtype = queries.dtype
    
    selection = torch.zeros(T, T, dtype=torch.bool, device=device)
    
    for i in range(T):
        scores_i = block_scores[i]
        finite_mask = torch.isfinite(scores_i)
        
        if num_blocks > 0 and KB > 0:
            sorted_vals, sorted_idx = torch.sort(scores_i, descending=True, stable=True)
            selected_blocks = []
            for val, idx in zip(sorted_vals.tolist(), sorted_idx.tolist()):
                if len(selected_blocks) >= KB:
                    break
                if val == float('-inf'):
                    break
                selected_blocks.append(idx)
        else:
            selected_blocks = []
        
        for b in selected_blocks:
            start = b * r
            end = start + r
            selection[i, start:end] = True
        
        tail_start = r * ((i + 1) // r)
        if tail_start <= i:
            selection[i, tail_start:i+1] = True
    
    output = torch.zeros(T, H, d, dtype=dtype, device=device)
    scale = 1.0 / (d ** 0.5)
    
    for i in range(T):
        sel = selection[i]
        idx = torch.nonzero(sel, as_tuple=False).flatten()
        
        q_i = queries[i]
        k_sel = keys[idx]
        v_sel = values[idx]
        
        dots = torch.einsum("hd,lhd->hl", q_i, k_sel) * scale
        weights = torch.softmax(dots, dim=-1)
        out_i = torch.einsum("hl,lhd->hd", weights, v_sel)
        output[i] = out_i
    
    return output, selection