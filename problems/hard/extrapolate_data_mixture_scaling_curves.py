import math
import torch

def data_mixture_extrapolation(
    mixture_names: list[str], data_sizes: torch.Tensor, losses: torch.Tensor,
    target_size: int | float, floor_candidates: torch.Tensor,
) -> dict:
    """
    Returns a dict: fits (list), target_predictions (tensor), winning_mixture, winning_index.
    """
    device = losses.device
    num_mixtures = len(mixture_names)

    fits = []
    target_predictions = torch.zeros(num_mixtures, dtype=torch.float64, device=device)

    for k in range(num_mixtures):
        D = data_sizes[k].to(torch.float64)
        L = losses[k].to(torch.float64)
        logD = torch.log(D)

        min_loss = torch.min(L).item()

        best_fit = None
        best_rmse = None

        for fc in floor_candidates:
            floor = float(fc.item())
            if floor >= min_loss:
                continue
            diff = L - floor
            if torch.any(diff <= 0):
                continue
            logDiff = torch.log(diff)

            n = D.shape[0]
            X = torch.stack([torch.ones(n, dtype=torch.float64, device=device), logD], dim=1)
            y = logDiff

            try:
                sol = torch.linalg.lstsq(X, y).solution
            except Exception:
                continue

            a = sol[0].item()
            b = sol[1].item()

            A = math.exp(a)
            alpha = -b

            if not (math.isfinite(A) and A > 0):
                continue
            if not (math.isfinite(alpha) and alpha > 0):
                continue

            pred = floor + A * torch.pow(D, -alpha)
            rmse = torch.sqrt(torch.mean((pred - L) ** 2)).item()

            if best_fit is None or rmse < best_rmse:
                best_rmse = rmse
                best_fit = {
                    "name": mixture_names[k],
                    "floor": float(floor),
                    "coefficient": float(A),
                    "exponent": float(alpha),
                    "rmse": float(rmse),
                }

        fits.append(best_fit)
        pred_target = best_fit["floor"] + best_fit["coefficient"] * (float(target_size) ** (-best_fit["exponent"]))
        target_predictions[k] = pred_target

    winning_index = int(torch.argmin(target_predictions).item())

    return {
        "fits": fits,
        "target_predictions": target_predictions,
        "winning_mixture": mixture_names[winning_index],
        "winning_index": winning_index,
    }
