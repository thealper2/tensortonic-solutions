import torch


def gptq_quantize(weight: torch.Tensor, hessian: torch.Tensor, bits: int, damp: float) -> dict:
    """
    Quantizes one column at a time and pushes each column's error onto the columns not yet quantized.
    """
    W_orig = weight.to(torch.float64)
    H = hessian.to(torch.float64)
    rows, cols = W_orig.shape
    top = (1 << (bits - 1)) - 1

    mean_diag = torch.diag(H).mean()
    H_damp = H.clone()
    H_damp.diagonal().add_(damp * mean_diag)

    L = torch.linalg.cholesky(H_damp)
    H_inv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(H_inv, upper=True)

    amax = W_orig.abs().amax(dim=1)
    scales = torch.where(amax > 0, amax / top, torch.ones_like(amax))

    W = W_orig.clone()
    q = torch.zeros(rows, cols, dtype=torch.int8, device=W.device)

    for j in range(cols):
        codes = torch.round(W[:, j] / scales)
        codes = torch.clamp(codes, -top, top)
        q[:, j] = codes.to(torch.int8)

        quantized_col = codes * scales
        err = (W[:, j] - quantized_col) / U[j, j]

        if j + 1 < cols:
            W[:, j + 1:] -= err[:, None] * U[j, j + 1:][None, :]

    dequantized = q.to(torch.float64) * scales.unsqueeze(1)

    return {
        "q": q,
        "scales": scales,
        "dequantized": dequantized,
    }