import torch

def ngram_hash_ids(token_ids: torch.Tensor, pad_id: int, multipliers: torch.Tensor, prime_sizes: list[list[int]]) -> torch.Tensor:
    """
    Returns the int64 hash ids of every suffix n-gram head at every position.
    """
    x = token_ids.to(torch.int64)
    B, T = x.shape
    N = multipliers.shape[0]
    mult = multipliers.to(torch.int64)

    pad = torch.full((B, N), int(pad_id), dtype=torch.int64, device=x.device)
    padded = torch.cat([pad, x], dim=1)

    head_outputs = []

    prev_mix = None
    for n in range(2, N + 1):
        mix = torch.zeros((B, T), dtype=torch.int64, device=x.device)
        for k in range(n):
            tok = padded[:, N - k:N - k + T]
            mix = torch.bitwise_xor(mix, tok * mult[k])

        primes = prime_sizes[n - 2]
        for j, prime in enumerate(primes):
            row = torch.remainder(mix, int(prime))
            head_outputs.append(row)

    result = torch.stack(head_outputs, dim=-1)
    return result.to(torch.int64)