import torch
import torch.nn.functional as F


def clip_loss_with_hard_negatives(image_emb: torch.Tensor, text_emb: torch.Tensor, hard_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Returns the contrastive loss with extra wrong captions, as a 0-dimensional tensor.
    """
    img = image_emb.to(torch.float32)
    txt = text_emb.to(torch.float32)

    img_n = img / img.norm(dim=1, keepdim=True)
    txt_n = txt / txt.norm(dim=1, keepdim=True)

    if hard_emb is not None and hard_emb.shape[0] > 0:
        hard = hard_emb.to(torch.float32)
        hard_n = hard / hard.norm(dim=1, keepdim=True)
        all_text = torch.cat([txt_n, hard_n], dim=0)
    else:
        all_text = txt_n

    N = img.shape[0]
    labels = torch.arange(N, device=img.device)

    logits_i2t = (img_n @ all_text.T) / temperature
    loss_i2t = F.cross_entropy(logits_i2t, labels)

    logits_t2i = (txt_n @ img_n.T) / temperature
    loss_t2i = F.cross_entropy(logits_t2i, labels)

    return 0.5 * (loss_i2t + loss_t2i)
