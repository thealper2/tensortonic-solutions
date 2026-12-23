import torch


def frame_energy_db(waveform: torch.Tensor, frame_length: int, hop_length: int) -> torch.Tensor:
    """
    Returns the energy of every full frame in decibels, as a float32 tensor of shape (num_frames,).
    """
    w = waveform.to(torch.float32)
    n = w.shape[0]

    if n < frame_length:
        return torch.empty(0, dtype=torch.float32, device=w.device)

    num_frames = (n - frame_length) // hop_length + 1
    frames = w.unfold(0, frame_length, hop_length)

    energy = (frames ** 2).mean(dim=1) + 1e-10
    db = 10.0 * torch.log10(energy)
    return db.to(torch.float32)