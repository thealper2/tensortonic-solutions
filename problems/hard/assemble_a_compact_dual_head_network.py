import torch
import torch.nn.functional as F

def compact_policy_value_network(
    x: torch.Tensor,
    trunk_weight: torch.Tensor,
    trunk_scale: torch.Tensor,
    trunk_shift: torch.Tensor,
    residual_parameters: list[dict],
    head_parameters: dict,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns: float32 tensors (policy_logits, values), shaped (B, N*N+1) and (B,).
    """
    dtype = torch.float32
    device = x.device

    def t(v):
        return torch.as_tensor(v, dtype=dtype, device=device)

    def channel_norm(z, gamma, beta):
        mean = z.mean(dim=(0, 2, 3), keepdim=True)
        var = z.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
        return gamma.view(1, -1, 1, 1) * (z - mean) / torch.sqrt(var + epsilon) + beta.view(1, -1, 1, 1)

    X = x.to(dtype)

    W0 = t(trunk_weight)
    h = F.conv2d(X, W0, stride=1, padding=1)
    h = channel_norm(h, t(trunk_scale), t(trunk_shift))
    h = F.relu(h)

    for blk in residual_parameters:
        h_in = h
        W1 = t(blk["conv1_weight"])
        r = F.conv2d(h, W1, stride=1, padding=1)
        r = channel_norm(r, t(blk["scale1"]), t(blk["shift1"]))
        r = F.relu(r)

        W2 = t(blk["conv2_weight"])
        r = F.conv2d(r, W2, stride=1, padding=1)
        r = channel_norm(r, t(blk["scale2"]), t(blk["shift2"]))

        h = F.relu(h_in + r)

    H = h

    Wp = t(head_parameters["policy_conv_weight"])
    p = F.conv2d(H, Wp, stride=1, padding=0)
    p = channel_norm(p, t(head_parameters["policy_scale"]), t(head_parameters["policy_shift"]))
    p = F.relu(p)
    p = p.flatten(1)
    L = p @ t(head_parameters["policy_linear_weight"]).T + t(head_parameters["policy_linear_bias"])

    Wv = t(head_parameters["value_conv_weight"])
    v = F.conv2d(H, Wv, stride=1, padding=0)
    v = channel_norm(v, t(head_parameters["value_scale"]), t(head_parameters["value_shift"]))
    v = F.relu(v)
    v = v.flatten(1)
    v = v @ t(head_parameters["value_hidden_weight"]).T + t(head_parameters["value_hidden_bias"])
    v = F.relu(v)
    v = v @ t(head_parameters["value_output_weight"]).T + t(head_parameters["value_output_bias"])
    v = torch.tanh(v)
    v = v.squeeze(-1)

    return (L.to(torch.float32), v.to(torch.float32))