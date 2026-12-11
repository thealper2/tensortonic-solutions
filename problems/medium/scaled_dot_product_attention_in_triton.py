import torch
import triton
import triton.language as tl


@triton.jit
def matmul_qk_kernel(
    Q_ptr, K_ptr, S_ptr,
    N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for di in range(0, D):
        q_col = tl.load(Q_ptr + offs_m * D + di, mask=offs_m < N, other=0.0)
        k_col = tl.load(K_ptr + offs_n * D + di, mask=offs_n < N, other=0.0)
        acc += q_col[:, None] * k_col[None, :]

    acc = acc * scale
    s_ptrs = S_ptr + offs_m[:, None] * N + offs_n[None, :]
    s_mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
    tl.store(s_ptrs, acc, mask=s_mask)


@triton.jit
def softmax_rows_kernel(
    S_ptr, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    row_ptr = S_ptr + row * N
    x = tl.load(row_ptr + cols, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(row_ptr + cols, y, mask=mask)


@triton.jit
def matmul_av_kernel(
    S_ptr, V_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for n in range(0, N):
        s_col = tl.load(S_ptr + offs_m * N + n, mask=offs_m < N, other=0.0)
        v_row = tl.load(V_ptr + n * D + offs_d, mask=offs_d < D, other=0.0)
        acc += s_col[:, None] * v_row[None, :]

    o_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    o_mask = (offs_m[:, None] < N) & (offs_d[None, :] < D)
    tl.store(o_ptrs, acc, mask=o_mask)

def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the three-stage attention: QK^T -> softmax -> @V."""
    N, D = Q.shape
    scale = 1.0 / (D ** 0.5)
    S = torch.empty((N, N), device=Q.device, dtype=torch.float32)

    BLOCK_M = 1
    BLOCK_N = 16
    BLOCK_D = 1
    while BLOCK_D < D:
        BLOCK_D *= 2
    BLOCK_N_PADDED = 1
    while BLOCK_N_PADDED < N:
        BLOCK_N_PADDED *= 2

    grid_qk = ((N + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    matmul_qk_kernel[grid_qk](
        Q, K, S, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    softmax_rows_kernel[(N,)](S, N, BLOCK_N=BLOCK_N_PADDED)

    grid_av = ((N + BLOCK_M - 1) // BLOCK_M,)
    matmul_av_kernel[grid_av](
        S, V, out, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )