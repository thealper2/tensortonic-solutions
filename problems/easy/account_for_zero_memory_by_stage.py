def zero_memory_accounting(parameter_bytes: int, gradient_bytes: int, optimizer_bytes: int, world_size: int) -> dict:
    """
    Returns a dict of integer byte counts: ddp, zero1, zero2, zero3.
    """
    P = parameter_bytes
    G = gradient_bytes
    O = optimizer_bytes
    R = world_size

    ceil_div = lambda a, b: -(-a // b)

    ddp = P + G + O
    zero1 = P + G + ceil_div(O, R)
    zero2 = P + ceil_div(G + O, R)
    zero3 = ceil_div(P + G + O, R)

    return {
        "ddp": ddp,
        "zero1": zero1,
        "zero2": zero2,
        "zero3": zero3,
    }