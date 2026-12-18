import torch
import torch.nn.functional as F

def alpha_go_residual_block(
    x: torch.Tensor,
    conv1_weight: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    conv2_weight: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """
    Returns: the float32 residual output, with the same shape and device as x.
    """
    x = x.to(torch.float32)
    w1 = conv1_weight.to(torch.float32)
    w2 = conv2_weight.to(torch.float32)
    g1 = scale1.to(torch.float32).view(1, -1, 1, 1)
    b1 = shift1.to(torch.float32).view(1, -1, 1, 1)
    g2 = scale2.to(torch.float32).view(1, -1, 1, 1)
    b2 = shift2.to(torch.float32).view(1, -1, 1, 1)

    def bn(t, gamma, beta):
        mean = t.mean(dim=(0, 2, 3), keepdim=True)
        var = t.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
        return gamma * (t - mean) / torch.sqrt(var + epsilon) + beta

    h = F.conv2d(x, w1, padding=1)
    h = bn(h, g1, b1)
    h = F.relu(h)

    y = F.conv2d(h, w2, padding=1)
    y = bn(y, g2, b2)
    y = F.relu(x + y)

    return y