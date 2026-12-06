def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """
    def d(a, b, c):
        return a * b + c

    base = d(a, b, c)
    vals = [a, b, c]
    partials = []
    for i in range(3):
        perturbed = vals.copy()
        perturbed[i] += h
        partials.append((d(*perturbed) - base) / h)

    return (base, partials[0], partials[1], partials[2])