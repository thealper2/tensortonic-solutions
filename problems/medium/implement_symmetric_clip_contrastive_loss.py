import torch

def symmetric_clip_loss(
    image_embeddings: torch.Tensor, text_embeddings: torch.Tensor, temperature: int | float,
) -> dict:
    """
    Returns a dict: loss and two directional accuracies (scalars), similarities (tensor).
    """
    dtype = image_embeddings.dtype
    device = image_embeddings.device

    v = image_embeddings.to(torch.float32)
    t = text_embeddings.to(torch.float32)

    v = F.normalize(v, p=2, dim=1, eps=1e-12)
    t = F.normalize(t, p=2, dim=1, eps=1e-12)

    S = (v @ t.T) / temperature

    B = S.shape[0]
    labels = torch.arange(B, device=device)

    loss_i2t = F.cross_entropy(S, labels)
    loss_t2i = F.cross_entropy(S.T, labels)
    loss = (loss_i2t + loss_t2i) / 2

    i2t_pred = torch.argmax(S, dim=1)
    t2i_pred = torch.argmax(S, dim=0)

    i2t_acc = (i2t_pred == labels).float().mean()
    t2i_acc = (t2i_pred == labels).float().mean()

    return {
        "loss": loss.to(dtype),
        "similarities": S.to(dtype),
        "image_to_text_accuracy": i2t_acc.to(dtype),
        "text_to_image_accuracy": t2i_acc.to(dtype),
    }