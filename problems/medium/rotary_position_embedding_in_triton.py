import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    N, D,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    half = D // 2
    pair_offs = tl.arange(0, BLOCK_SIZE)
    mask = pair_offs < half

    x_row = x_ptr + row * D
    cos_row = cos_ptr + row * half
    sin_row = sin_ptr + row * half
    out_row = out_ptr + row * D

    even = tl.load(x_row + 2 * pair_offs, mask=mask, other=0.0)
    odd = tl.load(x_row + 2 * pair_offs + 1, mask=mask, other=0.0)
    c = tl.load(cos_row + pair_offs, mask=mask, other=0.0)
    s = tl.load(sin_row + pair_offs, mask=mask, other=0.0)

    out_even = even * c - odd * s
    out_odd = even * s + odd * c

    tl.store(out_row + 2 * pair_offs, out_even, mask=mask)
    tl.store(out_row + 2 * pair_offs + 1, out_odd, mask=mask)

def solve(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the RoPE kernel: rotate pairs of channels with per-row (cos, sin) tables."""
    N, D = x.shape
    BLOCK_SIZE = 1
    while BLOCK_SIZE < D // 2:
        BLOCK_SIZE *= 2
    if BLOCK_SIZE < 1:
        BLOCK_SIZE = 1
    grid = (N,)
    rope_kernel[grid](x, cos, sin, out, N, D, BLOCK_SIZE=BLOCK_SIZE)