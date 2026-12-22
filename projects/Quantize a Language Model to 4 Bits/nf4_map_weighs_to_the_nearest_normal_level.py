NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
       -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]


def quantize_nf4(weights: list[float], block_size: int) -> dict:
    """
    Returns one 4-bit code per weight, one absmax per block and the dequantized weights.
    """
    codes = []
    absmax_list = []
    dequantized = []

    for start in range(0, len(weights), block_size):
        block = weights[start:start + block_size]
        absmax = max(abs(v) for v in block)
        absmax_list.append(float(absmax))

        for v in block:
            if absmax == 0:
                norm = 0.0
            else:
                norm = v / absmax
            code = min(range(16), key=lambda i: abs(norm - NF4[i]))
            codes.append(int(code))
            dequantized.append(float(NF4[code] * absmax))

    return {
        "codes": codes,
        "absmax": absmax_list,
        "dequantized": dequantized,
    }