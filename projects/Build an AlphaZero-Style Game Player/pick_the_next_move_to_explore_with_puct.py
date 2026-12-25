import math

def puct_select(visits: list, value_sums: list, priors: list, parent_visits: int, c_puct: float) -> dict:
    """
    Returns the PUCT score of every move and the index of the move to explore next.
    """
    sqrt_parent = math.sqrt(parent_visits)
    scores = []
    for i in range(len(visits)):
        n = visits[i]
        q = value_sums[i] / n if n > 0 else 0.0
        u = c_puct * priors[i] * sqrt_parent / (1 + n)
        scores.append(float(q + u))

    best_move = 0
    best_score = scores[0]
    for i in range(1, len(scores)):
        if scores[i] > best_score:
            best_score = scores[i]
            best_move = i

    return {"scores": scores, "move": best_move}