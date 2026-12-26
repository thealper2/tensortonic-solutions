import torch


def qrs_energy(signal: torch.Tensor, window: int) -> torch.Tensor:
    """
    Returns the moving average of the squared slope of the signal, as a float32 tensor of the same shape.
    """
    x = signal.to(torch.float32)
    N = x.shape[0]
    
    first = x[0]
    last = x[-1]
    padded = torch.cat([
        first.repeat(2),
        x,
        last.repeat(2)
    ])
    
    d = (2.0 * padded[3:N+3] + padded[4:N+4] - padded[0:N] - 2.0 * padded[1:N+1]) / 8.0
    
    sq = d * d
    
    h = window // 2
    prefix = torch.zeros(N + 1, dtype=torch.float32)
    prefix[1:] = torch.cumsum(sq, dim=0)
    
    starts = torch.clamp(torch.arange(N) - h, min=0)
    ends = torch.clamp(torch.arange(N) + h, max=N - 1)
    
    sums = prefix[ends + 1] - prefix[starts]
    counts = (ends - starts + 1).to(torch.float32)
    
    e = sums / counts
    return e.to(torch.float32)