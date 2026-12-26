import torch


def pick_peaks(feature: torch.Tensor, learn_samples: int, refractory: int) -> list:
    """
    Returns the sample indices of the detected beats as a list of Python ints, in time order.
    """
    f = feature.tolist()
    N = len(f)
    
    L = f[:learn_samples]
    S = max(L)
    M = sum(L) / len(L)
    T = M + 0.25 * (S - M)
    
    beats = []
    
    for i in range(1, N - 1):
        if not (f[i] > f[i - 1] and f[i] >= f[i + 1]):
            continue
        
        v = f[i]
        
        if beats and (i - beats[-1]) < refractory:
            if v > f[beats[-1]]:
                beats[-1] = i
                S = 0.125 * v + 0.875 * S
                T = M + 0.25 * (S - M)
            
        elif v > T:
            beats.append(i)
            S = 0.125 * v + 0.875 * S
            T = M + 0.25 * (S - M)
        else:
            M = 0.125 * v + 0.875 * M
            T = M + 0.25 * (S - M)
    
    return [int(b) for b in beats]