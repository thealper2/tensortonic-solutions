import torch


def average_precision(det_boxes: torch.Tensor, det_scores: torch.Tensor, det_image_ids: torch.Tensor,
                      gt_boxes: torch.Tensor, gt_image_ids: torch.Tensor, iou_threshold: float) -> dict:
    """
    Returns true_positive, precision, recall (one entry per detection, highest score first) and ap.
    """
    D = det_boxes.shape[0]
    G = gt_boxes.shape[0]
    
    if D == 0:
        return {
            "true_positive": torch.empty(0, dtype=torch.bool),
            "precision": torch.empty(0, dtype=torch.float64),
            "recall": torch.empty(0, dtype=torch.float64),
            "ap": 0.0,
        }
    
    db = det_boxes.to(torch.float64)
    ds = det_scores.to(torch.float32)
    di = det_image_ids.to(torch.int64)
    gb = gt_boxes.to(torch.float64)
    gi = gt_image_ids.to(torch.int64)
    
    order = torch.argsort(ds, descending=True, stable=True)
    
    db_s = db[order]
    di_s = di[order]
    
    claimed = torch.zeros(G, dtype=torch.bool)
    tp = torch.zeros(D, dtype=torch.bool)
    
    for k in range(D):
        best_iou = -1.0
        best_j = -1
        for j in range(G):
            if claimed[j]:
                continue
            if gi[j].item() != di_s[k].item():
                continue
            
            x1 = max(db_s[k, 0].item(), gb[j, 0].item())
            y1 = max(db_s[k, 1].item(), gb[j, 1].item())
            x2 = min(db_s[k, 2].item(), gb[j, 2].item())
            y2 = min(db_s[k, 3].item(), gb[j, 3].item())
            iw = max(0.0, x2 - x1)
            ih = max(0.0, y2 - y1)
            inter = iw * ih
            area_d = max(0.0, db_s[k, 2].item() - db_s[k, 0].item()) * max(0.0, db_s[k, 3].item() - db_s[k, 1].item())
            area_g = max(0.0, gb[j, 2].item() - gb[j, 0].item()) * max(0.0, gb[j, 3].item() - gb[j, 1].item())
            union = area_d + area_g - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_j = j
        
        if best_j >= 0 and best_iou >= iou_threshold:
            tp[k] = True
            claimed[best_j] = True
    
    ranks = torch.arange(1, D + 1, dtype=torch.float64)
    cum_tp = tp.cumsum(0).to(torch.float64)
    
    precision = cum_tp / ranks
    recall = cum_tp / float(G)
    
    smoothed = precision.flip(0).cummax(0).values.flip(0)
    
    ap_sum = 0.0
    for j in range(101):
        found = None
        for k in range(D):
            if 100 * int(cum_tp[k].item()) >= j * G:
                found = k
                break
        if found is not None:
            ap_sum += float(smoothed[found].item())
    
    ap = ap_sum / 101.0
    
    return {
        "true_positive": tp,
        "precision": precision.to(torch.float64),
        "recall": recall.to(torch.float64),
        "ap": float(ap),
    }