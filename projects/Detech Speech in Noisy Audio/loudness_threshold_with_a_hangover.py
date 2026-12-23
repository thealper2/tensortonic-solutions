import torch


def threshold_with_hangover(energy_db: torch.Tensor, threshold_db: float, hangover: int) -> torch.Tensor:
    """
    Returns a bool tensor: True for frames above the threshold and for the hangover frames after them.
    """
    e = energy_db.to(torch.float32)
    n = e.shape[0]
    result = torch.zeros(n, dtype=torch.bool, device=e.device)

    counter = hangover + 1
    for t in range(n):
        if float(e[t].item()) > threshold_db:
            counter = 0
        else:
            counter += 1

        if counter <= hangover:
            result[t] = True

    return result