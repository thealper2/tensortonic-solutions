import torch


def remove_baseline(signal: torch.Tensor, window: int) -> torch.Tensor:
    """
    Returns signal minus its centred moving average, as a float32 tensor of the same shape.
    """
    x = signal.to(torch.float32)
    N = x.shape[0]
    h = window // 2
    
    prefix = torch.zeros(N + 1, dtype=torch.float32, device=x.device)
    prefix[1:] = torch.cumsum(x, dim=0)
    
    starts = torch.clamp(torch.arange(N) - h, min=0)
    ends = torch.clamp(torch.arange(N) + h, max=N - 1)
    
    sums = prefix[ends + 1] - prefix[starts]
    counts = (ends - starts + 1).to(torch.float32)
    
    baseline = sums / counts
    return (x - baseline).to(torch.float32)