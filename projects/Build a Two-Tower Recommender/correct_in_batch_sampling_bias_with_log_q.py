import torch
import torch.nn.functional as F


def logq_corrected_loss(user_vecs: torch.Tensor, item_vecs: torch.Tensor,
                        item_ids: torch.Tensor, item_counts: torch.Tensor) -> float:
    """
    Returns the in-batch softmax loss with the log q correction and accidental hits removed.
    """
    u = user_vecs.to(torch.float32)
    i = item_vecs.to(torch.float32)
    ids = item_ids.to(torch.long)
    counts = item_counts.to(torch.float32)
    
    B = u.shape[0]
    
    scores = u @ i.T
    
    q = counts[ids] / counts.sum()
    log_q = torch.log(q)
    
    z = scores - log_q.unsqueeze(0)
    
    same_item = ids[:, None] == ids[None, :]
    diag_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    remove = same_item & ~diag_mask
    z = z.masked_fill(remove, float('-inf'))
    
    targets = torch.arange(B, device=z.device)
    loss = F.cross_entropy(z, targets)
    return float(loss.item())