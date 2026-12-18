import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    def loss_fn(a_, b_, c_, f_):
        e = a_ * b_ + c_
        return e * f_

    L = loss_fn(a, b, c, f)

    e = a * b + c
    analytic = [
        float(b * f),
        float(a * f),
        float(f),
        float(e),
    ]

    base = [a, b, c, f]
    numerical = []
    for i in range(4):
        pert = list(base)
        pert[i] = pert[i] + h
        L_pert = loss_fn(*pert)
        numerical.append(float((L_pert - L) / h))

    diffs = [abs(analytic[i] - numerical[i]) for i in range(4)]
    max_diff = float(max(diffs))

    return (float(L), analytic, numerical, max_diff)