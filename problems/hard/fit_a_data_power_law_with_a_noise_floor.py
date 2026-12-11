import torch

def fit_data_power_law(data_sizes: torch.Tensor, losses: torch.Tensor, target_sizes: torch.Tensor, floor_candidates: torch.Tensor) -> dict:
    """
    Returns a dict: floor, coefficient, exponent, predictions (float64 tensor), rmse.
    """
    D = data_sizes.to(torch.float64)
    L = losses.to(torch.float64)
    floors = floor_candidates.to(torch.float64)

    logD = torch.log(D)

    best = None

    for idx in range(floors.shape[0]):
        E = floors[idx]
        if not (E < L).all():
            continue

        y = torch.log(L - E)
        A_mat = torch.stack([torch.ones_like(logD), logD], axis=1)
        sol = torch.linalg.lstsq(A_mat, y.unsqueeze(1)).solution.squeeze(1)
        a = sol[0].item()
        b = sol[1].item()

        Acoef = torch.exp(torch.tensor(a, dtype=torch.float64)).item()
        alpha = -b

        if not (Acoef > 0 and alpha > 0):
            continue

        if not (math.isfinite(Acoef) and math.isfinite(alpha)):
            continue

        pred = E + Acoef * torch.pow(D, -alpha)
        rmse = torch.sqrt(torch.mean((pred - L) ** 2)).item()

        if best is None or rmse < best[0]:
            best = (rmse, float(E), Acoef, alpha)

    rmse, E, Acoef, alpha = best

    target = target_sizes.to(torch.float64)
    predictions = E + Acoef * torch.pow(target, -alpha)

    return {
        "floor": float(E),
        "coefficient": float(Acoef),
        "exponent": float(alpha),
        "predictions": predictions.to(torch.float64),
        "rmse": float(rmse),
    }
