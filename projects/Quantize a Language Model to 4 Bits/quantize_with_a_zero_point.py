def quantize_asymmetric(values: list[float], bits: int) -> dict:
    """
    Returns the integer codes, the scale, the zero point and the dequantized values.
    """
    top = (1 << bits) - 1
    lo = min(min(values), 0.0)
    hi = max(max(values), 0.0)

    if hi == lo:
        scale = 1.0
    else:
        scale = (hi - lo) / top

    zero_point = int(round(-lo / scale))

    q = []
    dequantized = []
    for v in values:
        code = int(round(v / scale)) + zero_point
        code = min(max(code, 0), top)
        q.append(code)
        dequantized.append((code - zero_point) * scale)

    return {
        "q": q,
        "scale": float(scale),
        "zero_point": int(zero_point),
        "dequantized": dequantized,
    }