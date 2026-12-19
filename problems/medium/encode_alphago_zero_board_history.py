import torch

def encode_go_history(history: list[torch.Tensor], to_play: int) -> torch.Tensor:
    """
    Returns: a float32 tensor of shape (17, board size, board size) on the history device.
    """
    device = history[0].device
    n = history[0].shape[0]
    
    planes = []
    for t in range(8):
        if t < len(history):
            board = history[t]
            current = (board == to_play).to(torch.float32)
            opponent = (board == -to_play).to(torch.float32)
        else:
            current = torch.zeros(n, n, dtype=torch.float32, device=device)
            opponent = torch.zeros(n, n, dtype=torch.float32, device=device)
        planes.append(current)
        planes.append(opponent)
    
    color_plane = torch.full((n, n), 1.0 if to_play == 1 else 0.0, dtype=torch.float32, device=device)
    planes.append(color_plane)
    
    return torch.stack(planes, dim=0)