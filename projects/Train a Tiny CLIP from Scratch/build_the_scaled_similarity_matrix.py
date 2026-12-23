import torch
import torch.nn.functional as F


def similarity_matrix(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Returns the (N, M) matrix of cosine similarities divided by the temperature.
    """
    img = image_emb.to(torch.float32)
    txt = text_emb.to(torch.float32)

    img_norm = img / img.norm(dim=1, keepdim=True)
    txt_norm = txt / txt.norm(dim=1, keepdim=True)

    sim = img_norm @ txt_norm.T
    scores = sim / temperature
    return scores.to(torch.float32)