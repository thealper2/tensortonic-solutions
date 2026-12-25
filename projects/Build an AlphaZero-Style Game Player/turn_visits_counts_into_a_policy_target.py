def visit_policy(visits: list, temperature: float) -> list:
    """
    Returns the probability of each move, proportional to visits ** (1 / temperature).
    """
    total = sum(visits)
    max_v = max(visits)

    if temperature == 0:
        best = [i for i, v in enumerate(visits) if v == max_v]
        share = 1.0 / len(best)
        result = [0.0] * len(visits)
        for i in best:
            result[i] = share
        return result

    inv_t = 1.0 / temperature
    weights = []
    for v in visits:
        if v == 0:
            weights.append(0.0)
        else:
            weights.append((v / max_v) ** inv_t)

    s = sum(weights)
    return [w / s for w in weights]