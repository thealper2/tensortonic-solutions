import torch

def alpha_go_policy_value_loss(
    policy_logits: torch.Tensor,
    predicted_values: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    parameters: list,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns scalar float32 tensors: total, policy, value, and regularization loss.
    """
    device = policy_logits.device
    dtype = torch.float32
    
    log_probs = torch.log_softmax(policy_logits.to(torch.float32), dim=-1)
    policy_loss = -(target_policies.to(torch.float32) * log_probs).sum(dim=-1).mean()
    
    diff = predicted_values.to(torch.float32) - target_values.to(torch.float32)
    value_loss = torch.mean(diff * diff)
    
    reg_loss = torch.zeros((), dtype=dtype, device=device)
    for p in parameters:
        reg_loss = reg_loss + torch.sum(p.to(torch.float32) ** 2)
        
    reg_loss = reg_loss * float(l2_coefficient)
    
    total_loss = policy_loss + value_loss + reg_loss
    
    return (
        total_loss.to(dtype),
        policy_loss.to(dtype),
        value_loss.to(dtype),
        reg_loss.to(dtype),
    )