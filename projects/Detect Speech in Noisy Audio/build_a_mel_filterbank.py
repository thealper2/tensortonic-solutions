import math
import torch


def mel_filterbank(n_mels: int, n_fft: int, sample_rate: int, f_min: float, f_max: float) -> torch.Tensor:
    """
    Returns a float32 tensor (n_mels, n_fft // 2 + 1) of triangular filters spaced evenly on the mel scale.
    """
    hz_to_mel = lambda f: 2595.0 * torch.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    f_min_t = torch.tensor(f_min, dtype=torch.float64)
    f_max_t = torch.tensor(f_max, dtype=torch.float64)
    m_min = hz_to_mel(f_min_t)
    m_max = hz_to_mel(f_max_t)

    m_points = torch.linspace(float(m_min), float(m_max), n_mels + 2, dtype=torch.float64)
    hz_points = mel_to_hz(m_points)

    n_freqs = n_fft // 2 + 1
    freqs = torch.arange(n_freqs, dtype=torch.float64) * sample_rate / n_fft

    left = hz_points[:-2].unsqueeze(1)
    center = hz_points[1:-1].unsqueeze(1)
    right = hz_points[2:].unsqueeze(1)

    f = freqs.unsqueeze(0)

    rising = (f - left) / (center - left)
    falling = (right - f) / (right - center)
    weights = torch.clamp(torch.minimum(rising, falling), min=0.0)
    
    return weights.to(torch.float32)