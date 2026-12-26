import torch


def match_anchors(anchors: torch.Tensor, gt_boxes: torch.Tensor, high_threshold: float, low_threshold: float, allow_low_quality: bool) -> torch.Tensor:
    """
    Returns one int64 label per anchor: an object index, -1 for background, or -2 for ignored.
    """
    a = anchors.to(torch.float64)
    A = a.shape[0]
    
    if gt_boxes.shape[0] == 0:
        return torch.full((A,), -1, dtype=torch.int64)
    
    g = gt_boxes.to(torch.float64)
    G = g.shape[0]
    
    a_x1 = a[:, None, 0]; a_y1 = a[:, None, 1]; a_x2 = a[:, None, 2]; a_y2 = a[:, None, 3]
    g_x1 = g[None, :, 0]; g_y1 = g[None, :, 1]; g_x2 = g[None, :, 2]; g_y2 = g[None, :, 3]
    
    ix1 = torch.maximum(a_x1, g_x1)
    iy1 = torch.maximum(a_y1, g_y1)
    ix2 = torch.minimum(a_x2, g_x2)
    iy2 = torch.minimum(a_y2, g_y2)
    iw = torch.clamp(ix2 - ix1, min=0.0)
    ih = torch.clamp(iy2 - iy1, min=0.0)
    inter = iw * ih
    
    area_a = torch.clamp(a_x2 - a_x1, min=0.0) * torch.clamp(a_y2 - a_y1, min=0.0)
    area_g = torch.clamp(g_x2 - g_x1, min=0.0) * torch.clamp(g_y2 - g_y1, min=0.0)
    union = area_a + area_g - inter
    iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    
    best_iou, best_idx = iou.max(dim=1)
    
    labels = torch.full((A,), -1, dtype=torch.int64)
    
    labels[best_iou >= high_threshold] = best_idx[best_iou >= high_threshold]
    
    ignore_mask = (best_iou >= low_threshold) & (best_iou < high_threshold)
    labels[ignore_mask] = -2
    
    if allow_low_quality:
        obj_max_iou = iou.max(dim=0).values
        for j in range(G):
            if obj_max_iou[j].item() == 0.0:
                continue
            tied = (iou[:, j] == obj_max_iou[j])
            labels[tied] = best_idx[tied]
    
    return labels