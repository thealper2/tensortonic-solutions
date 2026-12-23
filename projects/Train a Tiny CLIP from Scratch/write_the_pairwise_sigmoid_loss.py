import torch
import torch.nn.functional as F


def sigmoid_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, scale: float, bias: float) -> torch.Tensor:
    """
    Returns the pairwise sigmoid loss as a 0-dimensional tensor.
    """
    img = image_emb.to(torch.float32)
    txt = text_emb.to(torch.float32)

    img_n = img / img.norm(dim=1, keepdim=True)
    txt_n = txt / txt.norm(dim=1, keepdim=True)

    cos = img_n @ txt_n.T
    logits = scale * cos + bias

    N = img.shape[0]
    labels = 2.0 * torch.eye(N, dtype=torch.float32, device=img.device) - 1.0
    
    loss = -F.logsigmoid(labels * logits).sum() / N
    return loss