import torch


def pairwise_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor, box_format: str) -> torch.Tensor:
    """
    Returns the (N, M) float64 IoU matrix between two sets of boxes in the given format.
    """
    a = boxes_a.to(torch.float64)
    b = boxes_b.to(torch.float64)
    
    def to_corners(boxes):
        if box_format == "xyxy":
            return boxes
        elif box_format == "xywh":
            x1 = boxes[:, 0]
            y1 = boxes[:, 1]
            x2 = x1 + boxes[:, 2]
            y2 = y1 + boxes[:, 3]
            return torch.stack([x1, y1, x2, y2], dim=1)
        elif box_format == "cxcywh":
            cx = boxes[:, 0]
            cy = boxes[:, 1]
            w = boxes[:, 2]
            h = boxes[:, 3]
            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            x2 = cx + w / 2.0
            y2 = cy + h / 2.0
            return torch.stack([x1, y1, x2, y2], dim=1)
        else:
            raise ValueError(f"Unknown format: {box_format}")
    
    ac = to_corners(a)
    bc = to_corners(b)
    
    N = ac.shape[0]
    M = bc.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros(N, M, dtype=torch.float64, device=a.device)
    
    a_x1 = ac[:, None, 0]
    a_y1 = ac[:, None, 1]
    a_x2 = ac[:, None, 2]
    a_y2 = ac[:, None, 3]
    
    b_x1 = bc[None, :, 0]
    b_y1 = bc[None, :, 1]
    b_x2 = bc[None, :, 2]
    b_y2 = bc[None, :, 3]
    
    inter_x1 = torch.maximum(a_x1, b_x1)
    inter_y1 = torch.maximum(a_y1, b_y1)
    inter_x2 = torch.minimum(a_x2, b_x2)
    inter_y2 = torch.minimum(a_y2, b_y2)
    
    inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
    inter = inter_w * inter_h
    
    area_a = torch.clamp(a_x2 - a_x1, min=0.0) * torch.clamp(a_y2 - a_y1, min=0.0)
    area_b = torch.clamp(b_x2 - b_x1, min=0.0) * torch.clamp(b_y2 - b_y1, min=0.0)
    
    union = area_a + area_b - inter
    iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    
    return iou.to(torch.float64)