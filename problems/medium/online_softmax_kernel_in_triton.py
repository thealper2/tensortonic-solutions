import torch
import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_start = x_ptr + row * N

    m = float("-inf")
    l = 0.0

    col = 0
    while col < N:
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(row_start + offs, mask=mask, other=float("-inf")).to(tl.float32)

        m_chunk = tl.max(x, axis=0)
        m_new = tl.maximum(m, m_chunk)

        l = l * tl.exp(m - m_new)

        e = tl.exp(x - m_new)
        e = tl.where(mask, e, 0.0)
        l = l + tl.sum(e, axis=0)

        m = m_new
        col += BLOCK_SIZE

    out_row = out_ptr + row * N
    col = 0
    while col < N:
        offs = col + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(row_start + offs, mask=mask, other=float("-inf")).to(tl.float32)

        y = tl.exp(x - m) / l
        tl.store(out_row + offs, y, mask=mask)

        col += BLOCK_SIZE


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the online softmax kernel row-wise."""
    M, N = x.shape
    BLOCK_SIZE = 1024
    grid = (M,)
    online_softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)