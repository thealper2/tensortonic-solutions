import math
import torch


def decode_boxes(deltas: torch.Tensor, anchors: torch.Tensor, weights: list[float], image_width: int, image_height: int) -> torch.Tensor:
    """
    Returns the (N, 4) float64 boxes [x1, y1, x2, y2] that the offsets turn the anchors into.
    """
    d = deltas.to(torch.float64)
    a = anchors.to(torch.float64)
    
    wx, wy, ww, wh = weights
    dx = d[:, 0] / wx
    dy = d[:, 1] / wy
    dw = torch.clamp(d[:, 2] / ww, max=math.log(1000.0 / 16.0))
    dh = torch.clamp(d[:, 3] / wh, max=math.log(1000.0 / 16.0))
    
    ax1 = a[:, 0]
    ay1 = a[:, 1]
    ax2 = a[:, 2]
    ay2 = a[:, 3]
    
    aw = ax2 - ax1
    ah = ay2 - ay1
    axc = (ax1 + ax2) / 2.0
    ayc = (ay1 + ay2) / 2.0
    
    cx = axc + dx * aw
    cy = ayc + dy * ah
    w = aw * torch.exp(dw)
    h = ah * torch.exp(dh)
    
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    
    x1 = torch.clamp(x1, min=0.0, max=float(image_width))
    x2 = torch.clamp(x2, min=0.0, max=float(image_width))
    y1 = torch.clamp(y1, min=0.0, max=float(image_height))
    y2 = torch.clamp(y2, min=0.0, max=float(image_height))
    
    return torch.stack([x1, y1, x2, y2], dim=1).to(torch.float64)