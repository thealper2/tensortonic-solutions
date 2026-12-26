import torch


def nms(boxes: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """
    Returns the int64 indices of the boxes that survive, in order of decreasing score.
    """
    N = boxes.shape[0]
    if N == 0:
        return torch.empty(0, dtype=torch.int64)
    
    b = boxes.to(torch.float64)
    s = scores.to(torch.float32)
    c = classes.to(torch.int64)
    
    order = torch.argsort(s, descending=True, stable=True)
    
    removed = torch.zeros(N, dtype=torch.bool)
    kept = []
    
    for idx in order.tolist():
        if removed[idx]:
            continue
        kept.append(idx)
        for j in range(N):
            if j == idx or removed[j]:
                continue
            if c[j] != c[idx]:
                continue
            
            x1 = max(b[idx, 0].item(), b[j, 0].item())
            y1 = max(b[idx, 1].item(), b[j, 1].item())
            x2 = min(b[idx, 2].item(), b[j, 2].item())
            y2 = min(b[idx, 3].item(), b[j, 3].item())
            iw = max(0.0, x2 - x1)
            ih = max(0.0, y2 - y1)
            inter = iw * ih
            area_i = max(0.0, b[idx, 2].item() - b[idx, 0].item()) * max(0.0, b[idx, 3].item() - b[idx, 1].item())
            area_j = max(0.0, b[j, 2].item() - b[j, 0].item()) * max(0.0, b[j, 3].item() - b[j, 1].item())
            union = area_i + area_j - inter
            iou = inter / union if union > 0 else 0.0
            if iou > iou_threshold:
                removed[j] = True
    
    return torch.tensor(kept, dtype=torch.int64)