def progress_bonuses(path: list[list[int]], goal: list[int], discount: float) -> dict:
    """
    Returns each step's progress bonus and their discounted total.
    """
    def score(cell):
        return -abs(cell[0] - goal[0]) - abs(cell[1] - goal[1])

    bonuses = []
    for t in range(len(path) - 1):
        phi_curr = score(path[t])
        phi_next = score(path[t + 1])
        b = discount * phi_next - phi_curr
        bonuses.append(float(b))

    total = 0.0
    for t, b in enumerate(bonuses):
        total += (discount ** t) * b

    return {
        "bonuses": bonuses,
        "discounted_total": float(total),
    }