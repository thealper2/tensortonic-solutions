def local_vjp(operation: str, inputs: list, output: float, upstream_gradient: float) -> list:
    """
    Returns a list of float gradient contributions in input order.
    """
    g = upstream_gradient
    if operation == "add":
        return [g, g]
    elif operation == "mul":
        a, b = inputs
        return [g * b, g * a]
    elif operation == "tanh":
        t = output
        return [g * (1.0 - t * t)]