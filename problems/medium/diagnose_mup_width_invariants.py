import torch

def mup_invariant_diagnostics(
    widths: torch.Tensor, activation_rms: torch.Tensor,
    activation_change_rms: torch.Tensor, slope_tolerance: int | float,
) -> dict:
    """
    Returns a dict of slopes, intercepts, ratios (floats) and invariant decisions (bools).
    """
    w = widths.to(torch.float64)
    log_w = torch.log(w)
    n = w.shape[0]
    X = torch.stack([torch.ones(n, dtype=torch.float64, device=w.device), log_w], dim=1)

    log_a = torch.log(activation_rms.to(torch.float64))
    sol_a = torch.linalg.lstsq(X, log_a).solution
    a_intercept = float(sol_a[0].item())
    a_slope = float(sol_a[1].item())
    a_ratio = float((activation_rms.max() / activation_rms.min()).item())
    a_invariant = abs(a_slope) <= slope_tolerance

    log_c = torch.log(activation_change_rms.to(torch.float64))
    sol_c = torch.linalg.lstsq(X, log_c).solution
    c_intercept = float(sol_c[0].item())
    c_slope = float(sol_c[1].item())
    c_ratio = float((activation_change_rms.max() / activation_change_rms.min()).item())
    c_invariant = abs(c_slope) <= slope_tolerance

    return {
        "activation_slope": a_slope,
        "activation_intercept": a_intercept,
        "change_slope": c_slope,
        "change_intercept": c_intercept,
        "activation_ratio": a_ratio,
        "change_ratio": c_ratio,
        "activation_invariant": a_invariant,
        "change_invariant": c_invariant,
    }