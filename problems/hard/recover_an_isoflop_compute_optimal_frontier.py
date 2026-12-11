import torch

def isoflop_optimal_frontier(compute_budgets: torch.Tensor, parameter_counts: torch.Tensor, terminal_losses: torch.Tensor) -> dict:
    """
    Returns a dict: optima (list of dicts), frontier_scale, frontier_exponent.
    """
    C = compute_budgets.to(torch.float64)
    P = parameter_counts.to(torch.float64)
    L = terminal_losses.to(torch.float64)

    optima = []
    logN_opt = []
    logC = []

    n_budgets = C.shape[0]
    for i in range(n_budgets):
        x = torch.log(P[i])
        y = L[i]

        A = torch.stack([x * x, x, torch.ones_like(x)], dim=1)
        sol = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.squeeze(1)
        a, b, c = sol[0].item(), sol[1].item(), sol[2].item()

        x_star = -b / (2 * a)
        loss_star = a * x_star * x_star + b * x_star + c
        N_star = float(torch.exp(torch.tensor(x_star, dtype=torch.float64)).item())
        Ci = C[i].item()
        D_star = Ci / (6 * N_star)

        optima.append({
            "compute": float(Ci),
            "parameters": N_star,
            "tokens": float(D_star),
            "loss": float(loss_star),
        })

        logN_opt.append(x_star)
        logC.append(float(torch.log(C[i]).item()))

    lx = torch.tensor(logC, dtype=torch.float64)
    ly = torch.tensor(logN_opt, dtype=torch.float64)
    Af = torch.stack([torch.ones_like(lx), lx], dim=1)
    fsol = torch.linalg.lstsq(Af, ly.unsqueeze(1)).solution.squeeze(1)
    log_k = fsol[0].item()
    alpha = fsol[1].item()
    k = float(torch.exp(torch.tensor(log_k, dtype=torch.float64)).item())

    return {
        "optima": optima,
        "frontier_scale": k,
        "frontier_exponent": float(alpha),
    }