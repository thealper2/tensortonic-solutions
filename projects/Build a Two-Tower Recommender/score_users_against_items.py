import torch


def dot_scores(user_vecs: torch.Tensor, item_vecs: torch.Tensor) -> torch.Tensor:
    """
    Returns the dot product of every user vector with every item vector, shape (U, I).
    """
    u = user_vecs.to(torch.float32)
    i = item_vecs.to(torch.float32)
    return (u @ i.T).to(torch.float32)