import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """
    def poly(x):
        result = 0.0
        for k, c in enumerate(coefficients):
            result += c * (x ** k)
        return result

    fx = poly(x)
    fxh = poly(x + h)
    slope = (fxh - fx) / h

    return (float(fx), float(fxh), float(slope))