import torch
import triton
import triton.language as tl


@triton.jit
def gemv_kernel(
    a_ptr, x_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n
        mask_n = cols < N
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + cols[None, :] * stride_an
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        x = tl.load(x_ptr + cols, mask=mask_n, other=0.0)
        acc += tl.sum(a * x[None, :], axis=1)

    tl.store(out_ptr + offs_m, acc, mask=mask_m)


def solve(A: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch gemv_kernel: out = A @ x."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 64
    grid = (triton.cdiv(M, BLOCK_M),)
    gemv_kernel[grid](
        A, x, out,
        M, N,
        A.stride(0), A.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )