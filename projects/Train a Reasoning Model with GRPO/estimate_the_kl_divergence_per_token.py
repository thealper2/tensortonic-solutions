import torch


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the k3 estimate of the KL divergence for every token, 0 on padding.
    """
    lp = logp.to(torch.float32)
    rlp = ref_logp.to(torch.float32)
    m = mask.to(torch.float32)

    d = rlp - lp
    k3 = torch.exp(d) - d - 1.0
    return (k3 * m).to(torch.float32)