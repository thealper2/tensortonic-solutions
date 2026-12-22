import math
import torch


def merge_partials(m1: torch.Tensor, l1: torch.Tensor, acc1: torch.Tensor,
                   m2: torch.Tensor, l2: torch.Tensor, acc2: torch.Tensor) -> dict:
    """
    Returns the merged running max, running sum and unnormalized output.
    """
    m1 = m1.to(torch.float64)
    l1 = l1.to(torch.float64)
    acc1 = acc1.to(torch.float64)
    m2 = m2.to(torch.float64)
    l2 = l2.to(torch.float64)
    acc2 = acc2.to(torch.float64)

    m = torch.maximum(m1, m2)

    a1 = torch.exp(m1 - m)
    a2 = torch.exp(m2 - m)
    both_neg_inf = torch.isinf(m) & (m < 0)
    a1 = torch.where(both_neg_inf, torch.zeros_like(a1), a1)
    a2 = torch.where(both_neg_inf, torch.zeros_like(a2), a2)

    l = a1 * l1 + a2 * l2
    acc = a1[:, None] * acc1 + a2[:, None] * acc2

    return {
        "m": m,
        "l": l,
        "acc": acc,
    }