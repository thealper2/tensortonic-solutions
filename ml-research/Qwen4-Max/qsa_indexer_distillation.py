import torch

def qsa_indexer_distillation_losses(teacher_attention: torch.Tensor, indexer_scores: torch.Tensor, block_size: int, selected_blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the stage 1 and stage 2 indexer distillation losses as a tuple of scalar tensors.
    """
    P = teacher_attention
    I = indexer_scores
    r = block_size
    dtype = P.dtype
    device = P.device
    H, T, _ = P.shape
    nb = T // r
    
    summed = P.sum(dim=0)
    row_sum = summed.sum(dim=1, keepdim=True)
    a = summed / row_sum
    
    if nb == 0:
        zero = torch.zeros((), dtype=dtype, device=device)
        return zero, zero
    
    a_block_src = a[:, :nb * r].reshape(T, nb, r)
    a_bar = a_block_src.max(dim=2).values
    
    b_idx = torch.arange(nb, device=device)
    last_pos = b_idx * r + r - 1
    q_idx = torch.arange(T, device=device).unsqueeze(1)
    complete = last_pos.unsqueeze(0) <= q_idx 
    
    a_bar_masked = a_bar * complete.to(dtype)
    denom = a_bar_masked.sum(dim=1, keepdim=True)
    a_hat = a_bar_masked / denom 
    
    has_complete = complete.any(dim=1)
    
    def kl_over_set(i, block_mask):
        target = a_hat[i] * block_mask.to(dtype)
        t_sum = target.sum()
        if t_sum.item() == 0:
            return torch.zeros((), dtype=dtype, device=device)
        target = target / t_sum
        
        scores_i = I[i].to(dtype)
        neg_inf = float('-inf')
        masked_scores = torch.where(block_mask, scores_i, torch.full_like(scores_i, neg_inf))
        log_q = torch.log_softmax(masked_scores, dim=0)
        q = torch.exp(log_q)
        
        positive = target > 0
        terms = torch.where(
            positive,
            target * (torch.log(torch.where(positive, target, torch.ones_like(target))) - log_q),
            torch.zeros_like(target),
        )
        return terms.sum()
    
    loss1 = torch.zeros((), dtype=dtype, device=device)
    loss2 = torch.zeros((), dtype=dtype, device=device)
    count = 0
    
    for i in range(T):
        if not has_complete[i]:
            continue
        count += 1
        complete_i = complete[i]
        loss1 = loss1 + kl_over_set(i, complete_i)
        
        sel_i = selected_blocks[i].to(torch.bool)
        loss2 = loss2 + kl_over_set(i, sel_i)
    
    if count > 0:
        loss1 = loss1 / count
        loss2 = loss2 / count
    
    return loss1, loss2