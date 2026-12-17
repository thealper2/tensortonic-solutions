import torch
import torch.nn.functional as F

def policy_value_heads(
    features: torch.Tensor,
    policy_conv_weight: torch.Tensor,
    policy_scale: torch.Tensor,
    policy_shift: torch.Tensor,
    policy_linear_weight: torch.Tensor,
    policy_linear_bias: torch.Tensor,
    value_conv_weight: torch.Tensor,
    value_scale: torch.Tensor,
    value_shift: torch.Tensor,
    value_hidden_weight: torch.Tensor,
    value_hidden_bias: torch.Tensor,
    value_output_weight: torch.Tensor,
    value_output_bias: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns: float32 tensors (policy_logits, values), shaped (B, H*W+1) and (B,).
    """
    dtype = torch.float32
    device = features.device

    def t(v):
        return torch.as_tensor(v, dtype=dtype, device=device)

    F0 = features.to(dtype)

    def bn(z, gamma, beta):
        mean = z.mean(dim=(0, 2, 3), keepdim=True)
        var = z.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
        return gamma.view(1, -1, 1, 1) * (z - mean) / torch.sqrt(var + epsilon) + beta.view(1, -1, 1, 1)

    p = F.conv2d(F0, t(policy_conv_weight), stride=1, padding=0)
    p = bn(p, t(policy_scale), t(policy_shift))
    p = F.relu(p)
    p = p.flatten(1)
    L = p @ t(policy_linear_weight).T + t(policy_linear_bias)

    v = F.conv2d(F0, t(value_conv_weight), stride=1, padding=0)
    v = bn(v, t(value_scale), t(value_shift))
    v = F.relu(v)
    v = v.flatten(1)
    v = v @ t(value_hidden_weight).T + t(value_hidden_bias)
    v = F.relu(v)
    v = v @ t(value_output_weight).T + t(value_output_bias)
    v = torch.tanh(v).squeeze(-1)

    return (L.to(dtype), v.to(dtype))
