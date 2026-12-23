import math
import torch


def log_mel_spectrogram(waveform: torch.Tensor, n_fft: int, hop_length: int, filterbank: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 tensor (num_frames, n_mels): the log of the mel-band power of every frame.
    """
    w = waveform.to(torch.float32)
    n = w.shape[0]
    n_mels = filterbank.shape[0]
    
    if n < n_fft:
        return torch.empty((0, n_mels), dtype=torch.float32, device=w.device)
    
    frames = w.unfold(0, n_fft, hop_length)
    
    idx = torch.arange(n_fft, dtype=torch.float32, device=w.device)
    window = 0.5 - 0.5 * torch.cos(2.0 * math.pi * idx / n_fft)
    
    windowed = frames * window.unsqueeze(0)
    
    spectrum = torch.fft.rfft(windowed, dim=-1)
    power = spectrum.real ** 2 + spectrum.imag ** 2 
    
    fb = filterbank.to(torch.float32)
    mel_power = power @ fb.T 
    
    result = torch.log(mel_power + 1e-6)
    return result.to(torch.float32)