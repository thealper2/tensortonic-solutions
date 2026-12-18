import numpy as np

def exp_power_backward(x: float, exponent: float, upstream_gradient: float) -> tuple:
    """
    Returns a tuple of exp output, exp gradient, power output, and power gradient.
    """
    x = np.float64(x)
    n = np.float64(exponent)
    u = np.float64(upstream_gradient)

    y_exp = np.exp(x)
    g_exp = u * y_exp

    if n == 0.0:
        y_power = np.float64(1.0)
        g_power = np.float64(0.0)
    else:
        y_power = np.power(x, n)
        g_power = u * n * np.power(x, n - 1.0)

    return (float(y_exp), float(g_exp), float(y_power), float(g_power))
